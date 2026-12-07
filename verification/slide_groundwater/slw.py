"""Reader of Slide2 groundwater solver decks (.slw) and results (.w01).

Interoperability/verification tool only: Slide's model files are third-party
material and are never stored in this repository.  A .slim file is a ZIP
archive; the groundwater finite-element deck inside it (.slw) lists the
mesh (nodes, elements), the conductivity of each material, the fixed total
heads (``restraints: n: <node> tx: <head>``; ``f: 0`` = no flow) and the
edge inflows (``tractions: e: <element> side: <k> qn1: .. qn2: ..``).  The
.w01 file holds Slide's nodal total head and pressure head.

Format read from the files themselves (7 December 2026), not from a
specification:
* element node lists of 6- and 8-node elements alternate corner and
  mid-side nodes; the reader identifies mid-side nodes geometrically, so it
  does not depend on this;
* ``side: k`` (1-based) is the edge from Slide's corner k to corner k+1;
* Custom conductivity tables are given against pressure head in m
  (e.g. -10.19368 = -100 kPa / 9.81).
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ETYPE = {"cst_elementw": "tri3", "lst_elementw": "tri6",
         "lsq_elementw": "quad4", "qsq_elementw": "quad8"}


@dataclass
class SlideDeck:
    name: str
    analysis: str
    nodes: dict                    # id -> (x, y)
    elements: list                 # (id, etype, [slide node ids], material)
    materials: dict                # name -> dict
    heads: dict                    # node id -> total head
    noflow: list                   # node ids with f: 0
    tractions: list                # (element id, side 1-based, qn1, qn2)
    raw: str = ""
    extra: dict = field(default_factory=dict)


def _read_member(path: Path, suffix: str) -> str | None:
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.lower().endswith(suffix):
                return z.read(n).decode("latin-1")
    return None


def read_deck(path: Path) -> SlideDeck:
    text = _read_member(path, ".slw")
    if text is None:
        raise ValueError(f"{path.name}: no .slw groundwater deck")
    an = re.search(r"analysis:\s*(\S+)", text).group(1)
    nodes = {int(m.group(1)): (float(m.group(2)), float(m.group(3)))
             for m in re.finditer(r"^(\d+) x:\s*(\S+) y:\s*(\S+)", text, re.M)}
    body = text.split("groundwaters:", 1)[1]
    elements = []
    for m in re.finditer(r"^(\d+) type:\s*(\w+) nodes:\s*\[([^\]]+)\] material:\s*(\S+)",
                         body, re.M):
        et = ETYPE.get(m.group(2))
        if et is None:
            raise ValueError(f"unknown element type {m.group(2)}")
        elements.append((int(m.group(1)), et, [int(v) for v in m.group(3).split(",")],
                         m.group(4)))
    # materials
    mats = {}
    msec = text.split("material types:", 1)[1].split("element types:", 1)[0]
    blocks = re.split(r"^\s{2}(\w+) = ", msec, flags=re.M)
    for k in range(1, len(blocks), 2):
        nm, blk = blocks[k], blocks[k + 1]
        d = {"kratio": float(re.search(r"kratio:\s*(\S+)", blk).group(1)),
             "kangle": float(re.search(r"kangle:\s*(\S+)", blk).group(1)),
             "model": re.search(r"conductivity:\s*(\S+)", blk).group(1)}
        for key in ("SK", "Gardner_a", "Gardner_n", "Van_alpha", "Van_n", "Van_m",
                    "Van_m_calculated"):
            mm = re.search(rf"{key}:\s*(\S+)", blk)
            if mm:
                d[key] = float(mm.group(1))
        st = re.search(r"STYPE:\s*(\S+)", blk)
        if st:
            d["STYPE"] = st.group(1)
        pts = re.findall(r"\d+ pressure:\s*(\S+) cond:\s*(\S+)", blk)
        if pts:
            d["table"] = [(float(p), float(c)) for p, c in pts]
        mats[nm] = d
    rsec = text.split("restraints:", 1)[1].split("forces:", 1)[0]
    heads, noflow = {}, []
    for m in re.finditer(r"n:\s*(\d+)\s+(tx|f):\s*(\S+)", rsec):
        if m.group(2) == "tx":
            heads[int(m.group(1))] = float(m.group(3))
        else:
            noflow.append(int(m.group(1)))
    tsec = text.split("tractions:", 1)[1].split("load curve:", 1)[0]
    trac = [(int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)))
            for m in re.finditer(r"e:\s*(\d+) side:\s*(\d+).*?qn1:\s*(\S+).*?qn2:\s*(\S+)", tsec)]
    return SlideDeck(path.stem, an, nodes, elements, mats, heads, noflow, trac, raw=text)


def read_heads(path: Path, member_suffix: str = ".w01") -> dict:
    """Slide's nodal (total head, pressure head) from a result file."""
    text = _read_member(path, member_suffix)
    if text is None:
        raise ValueError(f"{path.name}: no {member_suffix}")
    out = {}
    started = False
    for ln in text.splitlines():
        if ln.startswith("# Node"):
            started = True
            continue
        if not started or ln.startswith("#"):
            continue
        v = ln.split()
        if len(v) == 1:
            continue
        if len(v) != 3:
            break
        try:
            out[int(v[0])] = (float(v[1]), float(v[2]))
        except ValueError:
            break
    return out


def to_mesh(deck: SlideDeck):
    """rift SeepageMesh (node indices 0..N-1) plus the maps between Slide's
    node ids and rift's indices, and the edge fluxes in rift's numbering."""
    from rift.seepage import SeepageMesh
    ids = sorted(deck.nodes)
    index = {nid: i for i, nid in enumerate(ids)}
    xy = np.array([deck.nodes[i] for i in ids])
    mat_names = sorted(deck.materials)
    connect, etypes, mats = [], [], []
    side_map = {}                                     # (element id, slide side) -> rift side
    for eid, et, nlist, mname in deck.elements:
        nc = 3 if et.startswith("tri") else 4
        P = np.array([deck.nodes[n] for n in nlist])
        if len(nlist) == nc:
            corners = list(nlist)
            mids = []
        else:
            # mid-side nodes: those at the midpoint of two other nodes
            is_mid = []
            for k in range(len(nlist)):
                others = [j for j in range(len(nlist)) if j != k]
                found = False
                for a in others:
                    for b in others:
                        if a < b and np.allclose(P[k], 0.5 * (P[a] + P[b]), atol=1e-6):
                            found = True
                is_mid.append(found)
            if sum(is_mid) != nc:
                # curved edges: fall back to the alternating corner/mid order
                is_mid = [k % 2 == 1 for k in range(len(nlist))]
            corners = [n for n, m in zip(nlist, is_mid) if not m]
            mids = [n for n, m in zip(nlist, is_mid) if m]
        C = np.array([deck.nodes[n] for n in corners])
        area = 0.5 * np.sum(C[:, 0] * np.roll(C[:, 1], -1) - C[:, 1] * np.roll(C[:, 0], -1))
        slide_corners = list(corners)
        if area < 0:
            corners = [corners[0]] + corners[1:][::-1]
        # mid nodes in rift's edge order (edge k from corner k to k+1)
        order_mids = []
        if mids:
            Pm = {n: np.array(deck.nodes[n]) for n in mids}
            for k in range(nc):
                a = np.array(deck.nodes[corners[k]])
                b = np.array(deck.nodes[corners[(k + 1) % nc]])
                best = min(mids, key=lambda n: np.hypot(*(Pm[n] - 0.5 * (a + b))))
                order_mids.append(best)
        connect.append([index[n] for n in corners + order_mids])
        etypes.append(et)
        mats.append(mat_names.index(mname))
        for s in range(1, nc + 1):
            ca, cb = slide_corners[s - 1], slide_corners[s % nc]
            for k in range(nc):
                if {corners[k], corners[(k + 1) % nc]} == {ca, cb}:
                    # rift's edge runs corner k -> k+1; flip flag if reversed
                    side_map[(eid, s)] = (k, corners[k] != ca)
    mesh = SeepageMesh(xy, connect, etypes, mats)
    eindex = {eid: i for i, (eid, *_r) in enumerate(deck.elements)}
    fluxes = []
    for eid, s, q1, q2 in deck.tractions:
        k, flip = side_map[(eid, s)]
        fluxes.append((eindex[eid], k, q2 if flip else q1, q1 if flip else q2))
    return mesh, index, mat_names, fluxes
