# PZA's Kenshi Motion Lab - Kenshi / Ogre .mesh (+ .skeleton) into a Model. Author: PZA. GPLv3.
# Uses the two small readers next to this file (mesh_read.py, skeleton_read.py), also by PZA.
import os
import numpy as np
from .. import mathx as mx
from ..model import Model, Skeleton
from . import mesh_read, skeleton_read

KENSHI_UNITS_PER_METRE = 10.0


def _sub_arrays(g):
    n = g['count']
    pos = nrm = uv = None
    for el in g['elements']:
        src, typ, sem, off, idx = el
        if sem == 1 and pos is None: pos = mesh_read.element_array(g, el)[:, :3]
        elif sem == 4 and nrm is None: nrm = mesh_read.element_array(g, el)[:, :3]
        elif sem == 7 and uv is None and idx == 0: uv = mesh_read.element_array(g, el)[:, :2]
    if pos is None: raise ValueError('submesh has no positions')
    if nrm is None: nrm = np.tile([0, 1, 0], (n, 1)).astype(float)
    if uv is None: uv = np.zeros((n, 2))
    return pos, nrm, uv


def _triangles(idx, op):
    """Index list -> triangles for Ogre's triangle list (4), strip (5) and fan (6); other operations have none."""
    idx = np.array(idx, np.int64)
    if op == 4: return idx[:len(idx) // 3 * 3].reshape(-1, 3)
    if op == 5 and len(idx) >= 3:
        t = np.stack([idx[:-2], idx[1:-1], idx[2:]], 1)
        t[1::2] = t[1::2][:, [1, 0, 2]]                 # every other strip triangle flips its winding
        return t
    if op == 6 and len(idx) >= 3: return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], 1)
    return np.zeros((0, 3), np.int64)


def load_mesh(path, skeleton_path=None, units_per_metre=KENSHI_UNITS_PER_METRE, name=None):
    is_blob = isinstance(path, (bytes, bytearray, memoryview)) or hasattr(path, 'read')
    m = mesh_read.read(path)
    P, N, UV, T, parts, BW = [], [], [], [], [], []
    base = 0; shared_done = False
    for s in m['subs']:
        g = s['geometry'] or m['shared']
        if g is None: continue
        if s['geometry'] is None:
            tri = _triangles(s['indices'], s.get('op', 4))
            if shared_done:
                parts.append({'material': None, 'tri_start': sum(len(x) for x in T), 'tri_count': len(tri)})
                T.append(tri + shared_base); continue
            shared_done = True; shared_base = base
            for vi, bone, w in m.get('shared_bones', []): BW.append((vi + base, bone, w))   # shared vertices: mesh-level skin
        else:
            tri = _triangles(s['indices'], s.get('op', 4))
        pos, nrm, uv = _sub_arrays(g)
        if len(tri) and tri.max() >= len(pos): raise ValueError('submesh index past its vertices')
        parts.append({'material': None, 'tri_start': sum(len(x) for x in T), 'tri_count': len(tri), 'ogre_material': s['material']})
        T.append(tri + base)
        for vi, bone, w in s['bones']: BW.append((vi + base, bone, w))
        P.append(pos); N.append(nrm); UV.append(uv); base += len(pos)
    mo = Model()
    mo.name = name or ('mesh' if is_blob else os.path.splitext(os.path.basename(str(path)))[0])
    k = 1.0 / units_per_metre
    mo.verts = np.concatenate(P) * k; mo.normals = mx.norm(np.concatenate(N)); mo.uvs = np.concatenate(UV); mo.tris = np.concatenate(T)
    mo.parts = parts; mo.source = {'kind': 'ogre', 'path': None if is_blob else path, 'units_per_metre': units_per_metre}
    sp = skeleton_path
    if sp is None and not is_blob and m.get('skeleton'):
        cand = os.path.join(os.path.dirname(str(path)), os.path.basename(m['skeleton']))
        sp = cand if os.path.exists(cand) else None
    if sp is None and not is_blob:                      # older meshes: the link is not always read; try <name>.skeleton
        cand = os.path.splitext(str(path))[0] + '.skeleton'
        sp = cand if os.path.exists(cand) else None
    if sp is not None and BW:
        ver, bones, parents, anims = skeleton_read.read(sp)
        handles = sorted(bones)
        hidx = {h: i for i, h in enumerate(handles)}
        sk = Skeleton()
        for h in handles:
            bname, pos, qxyzw, sc = bones[h]          # Ogre files store quaternions x, y, z, w (Ogre's order)
            sk.names.append(bname); sk.parents.append(hidx[parents[h]] if h in parents else -1)
            sk.rest_t.append(np.array(pos, float) * k); sk.rest_q.append(mx.norm(np.array(qxyzw, float))); sk.rest_s.append(np.array(sc, float))
        nv = len(mo.verts)
        J = np.zeros((nv, 4), np.int64); Wt = np.zeros((nv, 4))
        cnt = np.zeros(nv, int)
        for vi, bone, w in BW:
            c = cnt[vi]
            if c < 4 and bone in hidx: J[vi, c] = hidx[bone]; Wt[vi, c] = w; cnt[vi] += 1
        s_ = Wt.sum(1, keepdims=True); Wt = np.where(s_ > 0, Wt / np.maximum(s_, 1e-12), 0)
        unw = np.nonzero(s_[:, 0] <= 1e-8)[0]
        if len(unw) and len(mo.tris):
            # Kenshi's human_female.mesh has an orphan 0-weight head vertex: inherit skinning from weighted triangle mates
            for _ in range(2):
                if not len(unw): break
                unw_set = set(int(x) for x in unw)
                for a, b, c in mo.tris:
                     tri_v = (int(a), int(b), int(c))
                     if any(v in unw_set for v in tri_v):
                         donors = [v for v in tri_v if v not in unw_set]
                         if donors:
                             d0 = donors[0]
                             for v in tri_v:
                                 if v in unw_set:
                                     J[v] = J[d0]; Wt[v] = Wt[d0]; unw_set.discard(v)
                unw = np.array(sorted(unw_set), dtype=int)
        if len(unw) and len(sk.names):
            Wr = sk.world_rest()
            bpos = np.array([w[:3, 3] for w in Wr], dtype=float)
            for v in unw:
                bi = int(np.argmin(np.linalg.norm(bpos - mo.verts[v], axis=1)))
                J[v, 0] = bi; Wt[v, 0] = 1.0
        mo.skeleton, mo.joints, mo.weights = sk, J, Wt
        mo.ogre_animations = [a[0] for a in anims]
        mo.skeleton_file = None if isinstance(sp, (bytes, bytearray, memoryview)) or hasattr(sp, 'read') else sp
    return mo
