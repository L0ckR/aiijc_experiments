"""Visible native cells for Stack7 raw preprocessing and CPU CatBoost sources.

The notebook generator renders this file verbatim.  It deliberately imports no
project package and calls no project script: every operation is defined below.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tarfile
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from scipy.ndimage import binary_erosion, binary_fill_holes, label
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


STACK7_NATIVE_TARGETS = [
    "OUTPUT:abstract", "OUTPUT:artifacts", "OUTPUT:intersection", "OUTPUT:lowpoly",
    "OUTPUT:noisy", "OUTPUT:open", "OUTPUT:partial", "OUTPUT:scale", "OUTPUT:set",
    "OUTPUT:simple", "OUTPUT:quality",
]
STACK7_NATIVE_SCHEMA = "stack7_native_raw_geometry_v1"
STACK7_NATIVE_FALLBACK_TEST_IDS_SHA256 = "a79ae6981d1b66721cffeb60e1752d34f589ba26c0a9865a6ef44956956ce456"


def stack7_native_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stack7_native_ids_hash(values):
    return hashlib.sha256(json.dumps(list(map(str, values)), separators=(",", ":")).encode()).hexdigest()


def stack7_native_safe_extract(archive_path, destination):
    """Extract only regular files below a fresh private notebook directory."""
    archive_path, destination = Path(archive_path), Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("native extraction destination already populated: " + str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            members, names = archive.getmembers(), set()
            for member in members:
                name = PurePosixPath(member.name)
                if name.is_absolute() or not name.parts or ".." in name.parts or name in names:
                    raise ValueError("unsafe or duplicate archive member: " + member.name)
                names.add(name)
                if not (member.isdir() or member.isreg()):
                    raise ValueError("links/devices are forbidden in archive: " + member.name)
            for member in members:
                target = destination.joinpath(*PurePosixPath(member.name).parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True); continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None: raise ValueError("unreadable archive member: " + member.name)
                with source, target.open("xb") as output: shutil.copyfileobj(source, output, 1024 * 1024)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def stack7_native_safe_extract_zip(archive_path, destination):
    archive_path, destination = Path(archive_path), Path(destination)
    if destination.exists() and any(destination.iterdir()): raise FileExistsError("native extraction destination already populated: " + str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            names=set()
            for info in archive.infolist():
                name=PurePosixPath(info.filename)
                if name.is_absolute() or not name.parts or ".." in name.parts or name in names: raise ValueError("unsafe or duplicate ZIP member: "+info.filename)
                names.add(name)
                if info.is_dir(): continue
                target=destination.joinpath(*name.parts);target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output: shutil.copyfileobj(source,output,1024*1024)
    except Exception:
        shutil.rmtree(destination,ignore_errors=True);raise
    return destination


def stack7_native_find_data_root(input_path):
    root = Path(input_path)
    if not root.is_dir(): raise FileNotFoundError(root)
    candidates = ([root] if (root / "train.csv").is_file() else []) + [p.parent for p in root.rglob("train.csv")]
    candidates = sorted(set(candidates))
    if len(candidates) != 1: raise ValueError("expected exactly one directory containing train.csv, found " + str(len(candidates)))
    return candidates[0]


def stack7_native_csv(path):
    frame = pd.read_csv(path, dtype={"item_id": str})
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed:")]
    if "item_id" not in frame or frame.item_id.isna().any() or not frame.item_id.is_unique:
        raise ValueError("CSV needs nonempty unique item_id: " + str(path))
    frame["item_id"] = frame.item_id.astype(str).str.strip()
    if frame.item_id.eq("").any(): raise ValueError("blank item_id: " + str(path))
    return frame


def stack7_native_test_ids(data_root):
    data_root=Path(data_root)
    candidates=[]
    for directory in (data_root,data_root.parent):
        candidates.extend([directory/"test.csv",directory/"submission_template.csv",directory/"sample_submission.csv"])
        candidates.extend(sorted(directory.glob("*test*.csv")))
        candidates.extend(sorted(directory.glob("*submission*.csv")))
    candidate=next((path for path in candidates if path.is_file()),None)
    if candidate is not None:
        frame=stack7_native_csv(candidate)
    else:
        # The official template order is lexicographic.  Pinning its complete
        # ordered-list digest turns this archive-only fallback into a strict
        # assertion, rather than silently inventing a submission order.
        frame=pd.DataFrame({"item_id":sorted(stack7_native_index(data_root/"test",".png"))})
        if stack7_native_ids_hash(frame.item_id)!=STACK7_NATIVE_FALLBACK_TEST_IDS_SHA256:
            raise ValueError("archive test IDs do not match the pinned official fallback order")
        return frame, None
    forbidden = set(STACK7_NATIVE_TARGETS) | {name.removeprefix("OUTPUT:") for name in STACK7_NATIVE_TARGETS}
    leaked = sorted(forbidden & set(frame.columns))
    template_name=candidate.name.lower()
    if leaked and not ("submission" in template_name or "template" in template_name):
        raise ValueError("test ID CSV must not contain labels: " + repr(leaked))
    return frame[["item_id"]].copy(), candidate


def stack7_native_index(split_dir, suffix):
    found = {}
    for path in Path(split_dir).rglob("*" + suffix):
        if not path.is_file() or path.stem.endswith("-checkpoint"): continue
        if path.stem in found: raise ValueError("duplicate " + suffix + " item_id: " + path.stem)
        found[path.stem] = path
    return found


def prepare_raw_data(input_path, output_root, expected_train_rows=8964, expected_test_rows=669):
    """Normalize official raw input and return the only DATA object used below.

    ``input_path`` may be an extracted organizer folder, TAR, or ZIP.  An
    archive is extracted only under ``output_root/raw``. Test IDs are discovered
    in that input when a template exists; otherwise their pinned official order
    is recovered from the archive test filenames.
    """
    input_path, output_root = Path(input_path), Path(output_root)
    if input_path.is_file():
        raw_home = output_root / "raw"
        archive_hash = stack7_native_sha256(input_path)
        resume_path=output_root/"native_raw_completion.json"
        if raw_home.exists() and any(raw_home.iterdir()):
            if not resume_path.is_file(): raise FileExistsError("raw extraction exists without a native completion manifest")
            resume=json.loads(resume_path.read_text())
            if resume.get("archive_sha256")!=archive_hash: raise ValueError("raw extraction archive SHA differs from current DATA_INPUT")
            data_root=Path(resume.get("data_root",""))
            if not data_root.is_dir() or not data_root.is_relative_to(raw_home.resolve()): raise ValueError("native raw completion data path is invalid")
        else:
            (stack7_native_safe_extract_zip if input_path.suffix.lower()==".zip" else stack7_native_safe_extract)(input_path, raw_home)
            data_root = stack7_native_find_data_root(raw_home)
    else:
        data_root, archive_hash = stack7_native_find_data_root(input_path), None
    train = stack7_native_csv(data_root / "train.csv")
    missing = set(STACK7_NATIVE_TARGETS) - set(train.columns)
    if missing: raise ValueError("train.csv lacks targets: " + repr(sorted(missing)))
    raw_labels = train[STACK7_NATIVE_TARGETS].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    if not np.isfinite(raw_labels).all() or not np.isin(raw_labels, [0.0, 1.0]).all():
        raise ValueError("train labels must be finite exact 0/1 before cast")
    train[STACK7_NATIVE_TARGETS] = raw_labels.astype(np.int8)
    test, test_path = stack7_native_test_ids(data_root)
    if len(train) != expected_train_rows or len(test) != expected_test_rows:
        raise ValueError("unexpected train/test rows: %d/%d" % (len(train), len(test)))
    if set(train.item_id) & set(test.item_id): raise ValueError("train/test item_id collision")
    paths = {}
    for split, ids in (("train", train.item_id.tolist()), ("test", test.item_id.tolist())):
        png, mesh = stack7_native_index(data_root / split, ".png"), stack7_native_index(data_root / split, ".npz")
        wanted = set(ids)
        if set(png) != wanted or set(mesh) != wanted:
            raise ValueError(split + " PNG/NPZ coverage differs from authoritative IDs")
        paths[split] = {item: {"png": png[item], "npz": mesh[item]} for item in ids}
    normalized = output_root / "normalized"; normalized.mkdir(parents=True, exist_ok=True)
    train.to_csv(normalized / "train.csv", index=False); test.to_csv(normalized / "test_ids.csv", index=False)
    image_index = {item: paths["train"][item]["png"] for item in train.item_id}
    image_index.update({item: paths["test"][item]["png"] for item in test.item_id})
    train_labels = train.set_index("item_id")[STACK7_NATIVE_TARGETS].copy()
    DATA={"schema": STACK7_NATIVE_SCHEMA, "data_root": data_root, "output_root": output_root,
            "train": train, "test": test, "train_labels": train_labels, "image_index": image_index,
            "train_ids": train.item_id.tolist(), "test_ids": test.item_id.tolist(), "paths": paths,
            "train_csv_sha256": stack7_native_sha256(data_root / "train.csv"), "test_ids_sha256": stack7_native_sha256(test_path) if test_path else STACK7_NATIVE_FALLBACK_TEST_IDS_SHA256,
            "train_ids_sha256": stack7_native_ids_hash(train.item_id), "test_ids_order_sha256": stack7_native_ids_hash(test.item_id),
            "archive_sha256": archive_hash}
    if archive_hash:
        output_root.mkdir(parents=True,exist_ok=True)
        (output_root/"native_raw_completion.json").write_text(json.dumps({"schema":STACK7_NATIVE_SCHEMA,"archive_sha256":archive_hash,"data_root":str(data_root.resolve()),"train_ids_sha256":DATA["train_ids_sha256"],"test_ids_order_sha256":DATA["test_ids_order_sha256"]},indent=2)+"\n")
    return DATA


# The following raw87 implementation is a direct native rewrite of src/features.py.
def stack7_native_stats(x, prefix):
    x = np.asarray(x, dtype=np.float64); x = x[np.isfinite(x)]
    names = [f"{prefix}_{s}" for s in ("mean", "std", "min", "q10", "median", "q90", "max")]
    if not len(x): return names, [0.0] * len(names)
    return names, [float(v) for v in [x.mean(), x.std(), x.min(), *np.quantile(x, [.1, .5, .9]), x.max()]]


def stack7_native_mesh_features(npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        vertices, faces = np.asarray(data["vertices"], dtype=np.float64), np.asarray(data["faces"], dtype=np.int64)
    result = {"log_vertices": float(np.log1p(len(vertices))), "log_faces": float(np.log1p(len(faces))),
              "vertex_nonfinite_ratio": float(1 - np.isfinite(vertices).all(1).mean()) if len(vertices) else 1.0}
    vertices = np.nan_to_num(vertices, nan=0.0, posinf=0.0, neginf=0.0)
    valid = (faces >= 0).all(1) & (faces < len(vertices)).all(1) if len(faces) else np.zeros(0, bool)
    result["invalid_face_ratio"] = float(1 - valid.mean()) if len(faces) else 1.0; faces = faces[valid]
    if not len(vertices) or not len(faces): return result
    if len(faces) > 120000: faces = faces[np.linspace(0, len(faces) - 1, 120000, dtype=np.int64)]
    canonical = np.sort(faces, axis=1)
    result["repeated_vertex_face_ratio"] = float(((canonical[:, 0] == canonical[:, 1]) | (canonical[:, 1] == canonical[:, 2])).mean())
    result["duplicate_face_ratio"] = float(1 - len(np.unique(canonical, axis=0)) / len(faces))
    extent = vertices.max(0) - vertices.min(0); scale = max(float(extent.max()), 1e-12); vn = (vertices - vertices.mean(0)) / scale
    result.update({"bbox_" + a: float(extent[i] / scale) for i, a in enumerate("xyz")}); result["bbox_volume"] = float(np.prod(extent / scale))
    result["core_to_bbox"] = float(np.prod((np.quantile(vertices, .95, axis=0) - np.quantile(vertices, .05, axis=0)) / np.maximum(extent, 1e-12)))
    eigen = np.sort(np.maximum(np.linalg.eigvalsh(np.cov(vn, rowvar=False)), 0))[::-1]; eigen /= max(float(eigen.sum()), 1e-12)
    result.update({"pca_" + str(i): float(v) for i, v in enumerate(eigen)}); result["linearity"] = float((eigen[0]-eigen[1])/max(eigen[0],1e-12)); result["planarity"] = float((eigen[1]-eigen[2])/max(eigen[0],1e-12))
    names, values = stack7_native_stats(np.linalg.norm(vn, axis=1), "vertex_radius"); result.update(zip(names, values))
    tri = vertices[faces]; first, second = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]; cross = np.cross(first, second); double_area = np.linalg.norm(cross, axis=1); areas = double_area*.5/scale**2
    result["surface_area"] = float(areas.sum()); result["degenerate_face_ratio"] = float((double_area <= scale**2*1e-12).mean())
    tetra = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))/(6*scale**3)
    result.update(signed_volume_abs=float(abs(tetra.sum())), absolute_tetra_volume=float(np.abs(tetra).sum()), winding_consistency=float(abs(tetra.sum())/max(np.abs(tetra).sum(),1e-12)), surface_compactness=float(areas.sum()/max(abs(tetra.sum())**(2/3),1e-12)))
    names, values = stack7_native_stats(areas, "face_area"); result.update(zip(names, values))
    raw_edges = np.concatenate((faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]])); face_index = np.tile(np.arange(len(faces)),3); edges = np.sort(raw_edges,axis=1); order=np.lexsort((edges[:,1],edges[:,0])); edges,face_index=edges[order],face_index[order]
    unique, first_indices, counts = np.unique(edges,axis=0,return_index=True,return_counts=True)
    result.update(log_edges=float(np.log1p(len(unique))), boundary_edge_ratio=float((counts==1).mean()), manifold_edge_ratio=float((counts==2).mean()), nonmanifold_edge_ratio=float((counts>2).mean()), euler_over_faces=float((len(vertices)-len(unique)+len(faces))/max(len(faces),1)))
    names, values = stack7_native_stats(np.linalg.norm(vertices[unique[:,0]]-vertices[unique[:,1]],axis=1)/scale,"edge_length");result.update(zip(names,values))
    normals=cross/np.maximum(double_area[:,None],1e-12);result.update({"normal_abs_"+a:float(np.abs(normals[:,i]).mean()) for i,a in enumerate("xyz")})
    positions=first_indices[counts==2]; dihedral=np.clip(np.abs((normals[face_index[positions]]*normals[face_index[positions+1]]).sum(1)),0,1) if len(positions) else np.zeros(0)
    names, values=stack7_native_stats(dihedral,"adjacent_normal_cos");result.update(zip(names,values))
    used=np.unique(faces); adjacency=sparse.coo_matrix((np.ones(2*len(unique),dtype=np.uint8),(np.r_[unique[:,0],unique[:,1]],np.r_[unique[:,1],unique[:,0]])),shape=(len(vertices),len(vertices))).tocsr();_,labels=connected_components(adjacency,directed=False);_,sizes=np.unique(labels[used],return_counts=True)
    result.update(log_components=float(np.log1p(len(sizes))),largest_component_ratio=float(sizes.max()/len(used)),unused_vertex_ratio=float(1-len(used)/len(vertices)))
    names,values=stack7_native_stats(np.asarray(adjacency.sum(1)).ravel()[used],"vertex_degree");result.update(zip(names,values));rounded=np.round(vn/1e-7).astype(np.int64);result["duplicate_vertex_ratio"]=float(1-len(np.unique(rounded,axis=0))/len(vertices));return result


def stack7_native_render_features(png_path):
    with Image.open(png_path) as image:
        image=image.convert("RGB"); width,height=image.size; columns,rows=(3,2) if width>=height else (2,3)
        arrays=[np.asarray(image.crop((round(c*width/columns),round(r*height/rows),round((c+1)*width/columns),round((r+1)*height/rows))).resize((96,96)),dtype=np.float32)/255 for r in range(rows) for c in range(columns)]
    result={}; occupancy=[]; bbox=[]; detail=[]; saturation=[]
    for array in arrays:
        mask=1-array.min(2)>.04; occupancy.append(float(mask.mean()))
        if mask.any(): yy,xx=np.where(mask);bbox.append(float((yy.max()-yy.min()+1)*(xx.max()-xx.min()+1)/mask.size))
        else: bbox.append(0.)
        gray=array.mean(2);detail.append(float((np.abs(np.diff(gray,axis=0)).mean()+np.abs(np.diff(gray,axis=1)).mean())/2));saturation.append(float((array.max(2)-array.min(2))[mask].mean()) if mask.any() else 0.)
    for name,values in (("occupancy",occupancy),("render_bbox",bbox),("render_detail",detail),("render_saturation",saturation)):
        values=np.asarray(values);result.update({name+"_mean":float(values.mean()),name+"_std":float(values.std()),name+"_min":float(values.min()),name+"_max":float(values.max())})
    result["nearly_empty_views"]=float((np.asarray(occupancy)<.015).sum());result["view_occupancy_ratio"]=float(min(occupancy)/max(max(occupancy),1e-8));return result


def stack7_native_welded_topology(vertices, faces, max_faces=2000000):
    result={"weld_topology_available":0.}
    if len(faces)>max_faces or not len(vertices) or not len(faces) or not np.isfinite(vertices).all(): return result
    faces=np.asarray(faces,dtype=np.int64)
    if faces.ndim!=2 or faces.shape[1]!=3:return result
    faces=faces[((faces>=0)&(faces<len(vertices))).all(1)]
    if not len(faces):return result
    vertices=np.asarray(vertices,dtype=np.float64);scale=max(float(np.ptp(vertices,axis=0).max()),1e-12);unique,inverse=np.unique(np.rint((vertices-vertices.min(0))/(scale*1e-7)).astype(np.int64),axis=0,return_inverse=True);faces=inverse[faces];degenerate=(faces[:,0]==faces[:,1])|(faces[:,0]==faces[:,2])|(faces[:,1]==faces[:,2]);result["weld_collapsed_face_ratio"]=float(degenerate.mean());faces=faces[~degenerate]
    if not len(faces):return result
    count=len(unique);codes=[]
    for a,b in ((0,1),(1,2),(2,0)):
        low,high=np.minimum(faces[:,a],faces[:,b]),np.maximum(faces[:,a],faces[:,b]);codes.append(low*count+high)
    edge,multiplicity=np.unique(np.concatenate(codes),return_counts=True);a,b=edge//count,edge%count;graph=sparse.coo_matrix((np.ones(len(edge),dtype=np.uint8),(a,b)),shape=(count,count)).tocsr();_,component=connected_components(graph,directed=False);used=np.unique(faces);_,sizes=np.unique(component[used],return_counts=True)
    result.update(weld_topology_available=1.,weld_vertex_merge_ratio=float(1-count/len(vertices)),weld_boundary_edge_ratio=float(np.mean(multiplicity==1)),weld_nonmanifold_edge_ratio=float(np.mean(multiplicity>2)),weld_closed_edge_ratio=float(np.mean(multiplicity==2)),weld_log_components=float(np.log1p(len(sizes))),weld_largest_component_ratio=float(sizes.max()/len(used)),weld_small_component_vertex_ratio=float(sizes[sizes<=10].sum()/len(used)),weld_euler_over_faces=float((len(used)-len(edge)+len(faces))/len(faces)),weld_log_edges=float(np.log1p(len(edge))))
    return result


# The following stat_v1 implementation is a direct native rewrite of src/stat_features.py.
def stack7_native_distribution(values,prefix):
    x=np.asarray(values,dtype=float).ravel();x=x[np.isfinite(x)]
    if not len(x):return {prefix+"_available":0.}
    q=np.quantile(x,[.01,.05,.1,.25,.5,.75,.9,.95,.99]);sd=x.std();z=(x-x.mean())/max(sd,1e-12);h=np.histogram(x,bins=16)[0].astype(float);h=h[h>0]/len(x);out=dict(zip(["q01","q05","q10","q25","q50","q75","q90","q95","q99"],q));out.update(mean=x.mean(),std=sd,iqr=q[5]-q[3],mad=np.median(np.abs(x-q[4])),skew=np.mean(z**3),kurtosis=np.mean(z**4)-3,entropy=-np.sum(h*np.log(h)),available=1.);return {prefix+"_"+k:float(v) for k,v in out.items()}


def stack7_native_mesh_statistics(vertices,faces,seed=42):
    rng=np.random.default_rng(seed);v=np.asarray(vertices,dtype=float);f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3:raise ValueError("Expected vertices Nx3 and triangular faces Mx3")
    finite=np.isfinite(v).all(1);integer=np.isfinite(f).all(1)&(f==np.floor(f)).all(1);valid=integer&(f>=0).all(1)&(f<len(v)).all(1);f=f[valid].astype(np.int64);f=f[finite[f].all(1)];out={"tri_nonfinite_vertices":float((~finite).mean()) if len(v) else 1.,"tri_invalid_faces":float(1-len(f)/max(len(faces),1)),"tri_sampled":float(len(f)>50000)}
    if not finite.any() or not len(f):return out
    lo=v[finite].min(0);scale=max(float(np.ptp(v[finite],axis=0).max()),1e-12);v=(v-lo)/scale
    if len(f)>50000:f=f[rng.choice(len(f),50000,replace=False)]
    t=v[f];lengths=np.stack([np.linalg.norm(t[:,a]-t[:,b],axis=1) for a,b in ((0,1),(1,2),(2,0))],1);cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);da=np.linalg.norm(cross,axis=1);aspect=lengths.max(1)/np.maximum(lengths.min(1),1e-12)
    out.update(stack7_native_distribution(np.log1p(aspect),"tri_log_aspect"));out.update(stack7_native_distribution(2*np.sqrt(3)*da/np.maximum((lengths**2).sum(1),1e-12),"tri_regular"));out.update(stack7_native_distribution(np.log10(np.maximum(da*.5,1e-16)),"tri_log_area"));out.update(stack7_native_distribution(lengths.max(1),"tri_long_edge"))
    for threshold in (2,5,10,50):out["tri_aspect_gt"+str(threshold)]=float((aspect>threshold).mean())
    normals=cross/np.maximum(da[:,None],1e-12);good=da>1e-12
    if good.any():
        n=normals[good];w=da[good]/da[good].sum();moment=(n*w[:,None]).T@n;out.update({"tri_normal_eigen"+str(i):float(e) for i,e in enumerate(np.linalg.eigvalsh(moment))})
        for axis in range(3):out.update(stack7_native_distribution(n[:,axis],"tri_normal"+str(axis)))
        out["tri_axis_aligned"]=float(np.sum(w*(np.abs(n).max(1)>.98)))
        t=t[good];da=da[good];chosen=rng.choice(len(t),4096,p=da/da.sum());uv=rng.random((4096,2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1];points=t[chosen,0]+uv[:,0,None]*(t[chosen,1]-t[chosen,0])+uv[:,1,None]*(t[chosen,2]-t[chosen,0]);tree=cKDTree(points);distance,indices=tree.query(points[:1024],k=64,workers=1)
        for k in (8,24,64):
            local=points[indices[:,:k]];local=local-local.mean(1,keepdims=True);eig=np.maximum(np.linalg.eigvalsh(np.einsum("nki,nkj->nij",local,local)/k),0);a,b,c=eig[:,2],eig[:,1],eig[:,0];total=np.maximum(eig.sum(1),1e-16);a=np.maximum(a,1e-16);p=eig/total[:,None];features={"variation":c/total,"linearity":(a-b)/a,"planarity":(b-c)/a,"sphericity":c/a,"entropy":-(p*np.log(np.maximum(p,1e-16))).sum(1),"roughness":np.sqrt(c),"radius":distance[:,k-1]}
            for name,x in features.items():out.update(stack7_native_distribution(x,"local_k"+str(k)+"_"+name))
    return out


def stack7_native_render_statistics(path):
    with Image.open(path) as image:
        image=image.convert("RGB");width,height=image.size;columns,rows=(3,2) if width>=height else (2,3);views=[np.asarray(image.crop((round(c*width/columns),round(r*height/rows),round((c+1)*width/columns),round((r+1)*height/rows))).resize((128,128)),dtype=float)/255 for r in range(rows) for c in range(columns)]
    items=[]
    for a in views:
        mask=(1-a.min(2))>.04;components,n=label(mask);sizes=np.bincount(components.ravel())[1:];eroded=binary_erosion(mask);perimeter=(mask&~eroded).sum();row={"occupancy":mask.mean(),"components":np.log1p(n),"largest":sizes.max()/max(mask.sum(),1) if n else 0.,"holes":(binary_fill_holes(mask)&~mask).mean(),"perimeter_area":perimeter/max(mask.sum(),1),"border":np.r_[mask[0],mask[-1],mask[:,0],mask[:,-1]].mean(),"compact":4*np.pi*mask.sum()/max(perimeter**2,1)}
        if mask.any():yy,xx=np.where(mask);row.update(center_x=xx.mean()/128,center_y=yy.mean()/128,spread_x=xx.std()/128,spread_y=yy.std()/128)
        else:row.update(center_x=0.,center_y=0.,spread_x=0.,spread_y=0.)
        for delta in (1,2,4):m=eroded[:,delta:]&eroded[:,:-delta];d=np.linalg.norm(a[:,delta:]-a[:,:-delta],axis=2)[m];row["gradient"+str(delta)]=float(d.mean()) if len(d) else 0.;row["gradient"+str(delta)+"_q90"]=float(np.quantile(d,.9)) if len(d) else 0.
        for channel in range(3):
            x=a[:,:,channel][mask];h=np.histogram(x,bins=16,range=(0,1))[0].astype(float);h=h[h>0]/max(len(x),1);row["normal"+str(channel)+"_entropy"]=float(-(h*np.log(h)).sum())
        items.append(row)
    out={}
    for key in items[0]:
        values=np.array([row[key] for row in items]);out.update({"render_"+key+"_"+s:float(v) for s,v in (("mean",values.mean()),("std",values.std()),("min",values.min()),("max",values.max()))});out.update({"render_view"+str(i)+"_"+key:float(v) for i,v in enumerate(values)})
    return out


def stack7_native_item(DATA, split, item_id):
    record=DATA["paths"][split][item_id];mesh,png=record["npz"],record["png"]
    key={"schema":STACK7_NATIVE_SCHEMA,"mesh_sha256":stack7_native_sha256(mesh),"png_sha256":stack7_native_sha256(png)}
    cache=Path(DATA["output_root"])/"per_item"/split/(item_id+".json")
    if cache.is_file():
        saved=json.loads(cache.read_text())
        if saved.get("key")==key:return saved["row"]
    try:
        with np.load(mesh,allow_pickle=False) as raw: vertices,faces=raw["vertices"],raw["faces"]
        row={"item_id":item_id,"raw87":{**stack7_native_mesh_features(mesh),**stack7_native_render_features(png)},"topology":stack7_native_welded_topology(vertices,faces),"stat_v1":{**stack7_native_mesh_statistics(vertices,faces),**stack7_native_render_statistics(png)}}
    except Exception as error:
        raise RuntimeError("raw geometry extraction failed for "+item_id+": "+type(error).__name__) from error
    cache.parent.mkdir(parents=True,exist_ok=True);temporary=cache.with_suffix(".tmp."+uuid.uuid4().hex);temporary.write_text(json.dumps(stack7_native_json_safe({"key":key,"row":row}),allow_nan=False));temporary.replace(cache);return row


def stack7_native_json_safe(value):
    """Represent non-finite cached features as JSON null, restored by pandas as NaN."""
    if isinstance(value,dict): return {str(key):stack7_native_json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)): return [stack7_native_json_safe(item) for item in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.integer,np.bool_)): return value.item()
    return value


def stack7_native_extend_ordered_columns(columns, seen, row, field):
    """Add one cached row to a first-seen schema without retaining the row."""
    for column in row[field]:
        if column not in seen:
            seen.add(column);columns.append(column)


def stack7_native_cached_item_row(DATA, split, item_id):
    """Read a row validated in pass one, without reopening raw PNG/NPZ files."""
    cache=Path(DATA["output_root"])/"per_item"/split/(item_id+".json")
    if not cache.is_file(): raise FileNotFoundError("missing first-pass geometry cache: "+str(cache))
    saved=json.loads(cache.read_text())
    if saved.get("key",{}).get("schema")!=STACK7_NATIVE_SCHEMA or "row" not in saved:
        raise ValueError("invalid first-pass geometry cache: "+str(cache))
    return saved["row"]


def stack7_native_bounded_rows(DATA, split, ids, workers, phase):
    """Yield raw extraction rows in ID order with at most ``2 * workers`` jobs live.

    Ordered yielding preserves the historical first-seen feature-column order.
    In particular, unlike ``executor.map`` this does not submit all 9,633 raw
    mesh jobs at once or hold all completed row dictionaries in a list.
    """
    ids=list(ids);limit=max(1,int(workers))*2
    if workers==1:
        for position,item_id in enumerate(ids,1):
            yield item_id,stack7_native_item(DATA,split,item_id)
            if position%100==0 or position==len(ids): print(f"geometry {phase} {split}: {position}/{len(ids)}",flush=True)
        return
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        pending={};next_submit=0;next_yield=0
        while next_submit<len(ids) and len(pending)<limit:
            pending[next_submit]=pool.submit(stack7_native_item,DATA,split,ids[next_submit]);next_submit+=1
        while next_yield<len(ids):
            item_id=ids[next_yield];row=pending.pop(next_yield).result()
            yield item_id,row
            next_yield+=1
            if next_yield%100==0 or next_yield==len(ids): print(f"geometry {phase} {split}: {next_yield}/{len(ids)}",flush=True)
            while next_submit<len(ids) and len(pending)<limit:
                pending[next_submit]=pool.submit(stack7_native_item,DATA,split,ids[next_submit]);next_submit+=1


def stack7_native_interactions(frame):
    out={}
    for prefix in ("face_area","edge_length","vertex_radius","vertex_degree"):
        for num,den in (("std","mean"),("q90","median"),("max","median"),("q10","q90")):
            a,b=frame[prefix+"_"+num],frame[prefix+"_"+den];out["ratio_"+prefix+"_"+num+"_"+den]=a/b.where(b.abs()>1e-12)
    for a,b in (("surface_area","bbox_volume"),("signed_volume_abs","bbox_volume"),("absolute_tetra_volume","signed_volume_abs"),("occupancy_std","occupancy_mean"),("render_detail_mean","occupancy_mean"),("boundary_edge_ratio","manifold_edge_ratio")):out["ratio_"+a+"_"+b]=frame[a]/frame[b].where(frame[b].abs()>1e-12)
    return out


def stack7_native_cleaned_geometry(frame):
    result=frame.copy();sampled=result.log_faces>np.log1p(120000)+1e-9;affected=["boundary_edge_ratio","manifold_edge_ratio","nonmanifold_edge_ratio","euler_over_faces","log_components","largest_component_ratio","unused_vertex_ratio","surface_area","signed_volume_abs","absolute_tetra_volume","surface_compactness","log_edges"]+[c for c in result if c.startswith("vertex_degree_") or c.startswith("ratio_")];result.loc[sampled,[c for c in affected if c in result]]=np.nan;result["clean_original_faces_sampled"]=sampled.astype(float);return result


def build_geometry_tables(DATA, workers=1, resume=True):
    """Compute raw87/topology/stat_v1 in bounded first and flat-table second passes.

    The first pass validates or creates each existing per-item JSON cache and
    discovers the complete first-seen schema.  The second pass rereads only
    those small JSON records into preallocated numeric arrays.  Raw mesh/image
    arrays and a corpus-sized ``list[dict]`` are therefore never retained.
    """
    if workers < 1: raise ValueError("workers must be positive")
    split_ids={split:list(map(str,ids)) for split,ids in (("train",DATA["train_ids"]),("test",DATA["test_ids"]))}
    schemas={field:[] for field in ("raw87","topology","stat_v1")};seen={field:set() for field in schemas}
    for split in ("train","test"):
        for _,row in stack7_native_bounded_rows(DATA,split,split_ids[split],workers,"cache"):
            for field in schemas: stack7_native_extend_ordered_columns(schemas[field],seen[field],row,field)
    outputs={}
    for split in ("train","test"):
        ids=split_ids[split];arrays={field:np.full((len(ids),len(columns)),np.nan,dtype=np.float64) for field,columns in schemas.items()};locations={field:{name:index for index,name in enumerate(columns)} for field,columns in schemas.items()}
        for position,item_id in enumerate(ids,1):
            row=stack7_native_cached_item_row(DATA,split,item_id)
            for field in schemas:
                values=row[field];target=arrays[field][position-1];index=locations[field]
                for name,value in values.items(): target[index[name]]=value
            if position%100==0 or position==len(ids): print(f"geometry table {split}: {position}/{len(ids)}",flush=True)
        raw=pd.DataFrame(arrays["raw87"],index=ids,columns=schemas["raw87"]).replace([np.inf,-np.inf],0).fillna(0)
        topology=pd.DataFrame(arrays["topology"],index=ids,columns=schemas["topology"])
        stat=pd.DataFrame(arrays["stat_v1"],index=ids,columns=schemas["stat_v1"])
        for frame in (raw,topology,stat): frame.index.name="item_id"
        outputs[split]={"raw87":raw,"topology":topology,"stat_v1":stat}
    for kind in ("raw87","topology","stat_v1"):
        left,right=outputs["train"][kind],outputs["test"][kind]
        if list(left.columns)!=list(right.columns): raise ValueError(kind+" train/test column drift")
    all_frames={}
    for split in ("train","test"):
        base,topology,stat=outputs[split]["raw87"],outputs[split]["topology"],outputs[split]["stat_v1"];extra=stat.select_dtypes(include=[np.number]);topo=topology.select_dtypes(include=[np.number]);joined=base.join(topo,validate="one_to_one").join(extra,validate="one_to_one");ratios=pd.DataFrame(stack7_native_interactions(base),index=base.index);all_frames[split]=joined.join(ratios,validate="one_to_one")
    if list(all_frames["train"].columns)!=list(all_frames["test"].columns):raise ValueError("assembled train/test column drift")
    cleaned={split:stack7_native_cleaned_geometry(all_frames[split]) for split in ("train","test")}
    if list(cleaned["train"].columns)!=list(cleaned["test"].columns):raise ValueError("cleaned train/test column drift")
    return {"train":cleaned["train"],"test":cleaned["test"],"raw_train":outputs["train"]["raw87"],"raw_test":outputs["test"]["raw87"],"topology_train":outputs["train"]["topology"],"topology_test":outputs["test"]["topology"],"stat_v1_train":outputs["train"]["stat_v1"],"stat_v1_test":outputs["test"]["stat_v1"],"raw87_columns":outputs["train"]["raw87"].columns.tolist(),"all_columns":cleaned["train"].columns.tolist()}


class stack7_native_FeatureCleaner:
    def fit(self, frame):
        clean=frame.replace([np.inf,-np.inf],np.nan).astype(float);self.columns=[];self.dropped={};signatures={}
        for column in clean:
            if clean[column].nunique(dropna=False)<=1:self.dropped[column]="constant_on_fit";continue
            signature=pd.util.hash_pandas_object(clean[column],index=False).values.tobytes()
            if signature in signatures:self.dropped[column]="duplicate_of:"+signatures[signature];continue
            signatures[signature]=column;self.columns.append(column)
        if not self.columns:raise ValueError("no nonconstant fit features")
        return self
    def transform(self,frame):return frame[self.columns].replace([np.inf,-np.inf],np.nan).astype(float)


def fit_cpu_source(source, tables, train_labels, fit_ids, predict_ids, seed, model_dir=None, threads=4):
    """Fit one Stack7 CPU source with preprocessing fitted exclusively on fit_ids."""
    if source not in ("stat_current","convnext_geometry"):raise ValueError("unknown CPU source")
    labels=train_labels.copy();labels.index=labels.index.astype(str);fit_ids,predict_ids=list(map(str,fit_ids)),list(map(str,predict_ids))
    if not set(fit_ids)<=set(labels.index) or set(fit_ids)&set(predict_ids):raise ValueError("invalid fit/predict ID split")
    combined=pd.concat([tables["train"],tables["test"]]);
    if not combined.index.is_unique or not set(fit_ids+predict_ids)<=set(combined.index):raise ValueError("tables do not cover requested IDs")
    if source=="stat_current":frame=combined
    else:frame=pd.concat([tables["raw_train"],tables["raw_test"]])
    cleaner=stack7_native_FeatureCleaner().fit(frame.loc[fit_ids]);x_fit,x_predict=cleaner.transform(frame.loc[fit_ids]),cleaner.transform(frame.loc[predict_ids])
    y=labels.loc[fit_ids,STACK7_NATIVE_TARGETS].apply(pd.to_numeric,errors="raise").to_numpy(np.float64)
    if not np.isfinite(y).all() or not np.isin(y,[0.,1.]).all():raise ValueError("labels are not exact binary")
    recipe={"stat_current":dict(iterations=800,depth=6,learning_rate=.05,l2_leaf_reg=5.,random_strength=.5,bootstrap_type="Bernoulli",subsample=.85),"convnext_geometry":dict(iterations=1200,depth=7,learning_rate=.045,l2_leaf_reg=5.,random_strength=.5,bootstrap_type="Bernoulli",subsample=.85)}[source]
    from catboost import CatBoostClassifier
    probability=np.empty((len(predict_ids),len(STACK7_NATIVE_TARGETS)),np.float32);models=[]
    if model_dir is not None:Path(model_dir).mkdir(parents=True,exist_ok=True)
    for index,target in enumerate(STACK7_NATIVE_TARGETS):
        model=CatBoostClassifier(**recipe,loss_function="Logloss",auto_class_weights="SqrtBalanced",random_seed=int(seed),task_type="CPU",thread_count=int(threads),verbose=False,allow_writing_files=False);model.fit(x_fit,y[:,index].astype(np.int8));probability[:,index]=model.predict_proba(x_predict)[:,1];models.append(model)
        if model_dir is not None:model.save_model(Path(model_dir)/(target.removeprefix("OUTPUT:")+".cbm"))
    result={"source":source,"item_id":np.asarray(predict_ids),"probability":probability,"models":models,"cleaner_columns":cleaner.columns,"cleaner_dropped":cleaner.dropped,"fit_ids_sha256":stack7_native_ids_hash(fit_ids),"predict_ids_sha256":stack7_native_ids_hash(predict_ids)}
    if model_dir is not None:
        state={key:value for key,value in result.items() if key not in {"models","probability","item_id"}}
        state.update(target_columns=STACK7_NATIVE_TARGETS,recipe=recipe,ordered_columns=cleaner.columns,checkpoint_sha256={target:stack7_native_sha256(Path(model_dir)/(target.removeprefix("OUTPUT:")+".cbm")) for target in STACK7_NATIVE_TARGETS})
        (Path(model_dir)/"preprocessing.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    return result


def replay_cpu_source(checkpoint_dir, tables, predict_ids):
    """Reload CatBoost checkpoints and exact ordered preprocessing for replay."""
    checkpoint_dir=Path(checkpoint_dir);state=json.loads((checkpoint_dir/"preprocessing.json").read_text())
    source=state.get("source")
    if source not in ("stat_current","convnext_geometry"):raise ValueError("invalid saved CPU source")
    columns=state.get("ordered_columns")
    if not isinstance(columns,list) or not columns or columns!=state.get("cleaner_columns"):raise ValueError("invalid saved ordered cleaner columns")
    predict_ids=list(map(str,predict_ids))
    if source=="stat_current":frame=pd.concat([tables["train"],tables["test"]])
    else:frame=pd.concat([tables["raw_train"],tables["raw_test"]])
    if not frame.index.is_unique or not set(predict_ids)<=set(frame.index) or not set(columns)<=set(frame.columns):raise ValueError("replay tables do not cover saved preprocessing")
    x=frame.loc[predict_ids,columns].replace([np.inf,-np.inf],np.nan).astype(float)
    from catboost import CatBoostClassifier
    probability=np.empty((len(predict_ids),len(STACK7_NATIVE_TARGETS)),np.float32)
    for index,target in enumerate(STACK7_NATIVE_TARGETS):
        path=checkpoint_dir/(target.removeprefix("OUTPUT:")+".cbm")
        if not path.is_file() or stack7_native_sha256(path)!=state["checkpoint_sha256"].get(target):raise ValueError("checkpoint missing or changed: "+target)
        model=CatBoostClassifier();model.load_model(path);probability[:,index]=model.predict_proba(x)[:,1]
    if not np.isfinite(probability).all() or np.any(probability<0) or np.any(probability>1):raise ValueError("invalid replay probabilities")
    return {"source":source,"item_id":np.asarray(predict_ids),"probability":probability,"predict_ids_sha256":stack7_native_ids_hash(predict_ids),"preprocessing":state}
