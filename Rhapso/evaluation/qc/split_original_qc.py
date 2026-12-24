"""Split QC over original tile pairs, using real saved detections only.

The solver defines synthetic labels with label.startswith('splitPoints').
Real split-local detections are lifted into their original tile coordinates.
Their PRE/POST positions retain the full transforms of the split children.
No interest point detection, matching, or solving is repeated here.
"""

from collections import Counter
from copy import copy
from dataclasses import dataclass
import itertools

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from Rhapso.evaluation.detection_qc import DetectionQC, Tile, _join_uri, _open_image_level
from .matching_qc_common import MatchingData, MatchingImages, _apply_transform


@dataclass
class OriginalSplitImages:
    images: MatchingImages
    patches: dict


def _project_original_volume(volume, source, step, origin, models, start, stop):
    """Stream one parent render into BOTH MIPs, using resident source pixels.

    models contains a single parent PRE affine, or the actual child POST
    affines. Children choose source coordinates; they never reopen images.
    Overlapping solved crops retain the existing maximum-intensity policy.
    """
    x0, y0, z0 = map(int, start)
    x1, y1, z1 = map(int, stop)
    height, width = y1-y0, x1-x0
    xy = np.full((height, width), -np.inf, np.float32)
    xz = np.full((z1-z0, width), -np.inf, np.float32)
    depth = max(1, min(16, 500_000 // max(1, height*width)))
    for z_start in range(z0, z1, depth):
        z_stop = min(z1, z_start+depth)
        slab = np.full((z_stop-z_start, height, width), -np.inf, np.float32)
        for inverse, offset, size, low, high in models:
            lo = np.maximum([x0,y0,z_start], low)
            hi = np.minimum([x1,y1,z_stop], high)
            if np.any(hi<=lo):
                continue
            xx, yy, zz = map(int, lo)
            sx, sy, sz = map(int, hi-lo)
            grid = np.indices((sz,sy,sx), dtype=float)
            canvas_xyz = grid.reshape(3,-1)[::-1].T + lo
            world = (canvas_xyz + origin) * step
            local = _apply_transform(world, inverse)
            valid = np.isfinite(local).all(axis=1)
            valid &= np.all((local>=-1e-7) & (local<=size-1+1e-7), axis=1)
            sampled = np.full(len(local), -np.inf, np.float32)
            if valid.any():
                parent_local = local[valid] + offset
                coordinates = ((parent_local-source.local_origin_xyz)/step)[:,::-1].T
                values = map_coordinates(volume, coordinates, order=1, mode="constant",
                                         cval=-np.inf, prefilter=False)
                sampled[valid] = np.where(np.isfinite(values), values, -np.inf)
            region = slab[zz-z_start:zz-z_start+sz, yy-y0:yy-y0+sy, xx-x0:xx-x0+sx]
            np.maximum(region, sampled.reshape(sz,sy,sx), out=region)
        np.maximum(xy, slab.max(axis=0), out=xy)
        xz[z_start-z0:z_stop-z0] = slab.max(axis=1)
    return {"xy":((y0,y1,x0,x1),xy), "xz":((z0,z1,x0,x1),xz)}


class SplitOriginalQCMixin:
    """Evaluate real split matches once per original tile pair."""

    @staticmethod
    def _original_geometry_overlaps(originals, pre_transforms):
        """Return positive-volume overlaps of the original XML tile volumes.

        Use each original ViewSetup's full local extent [0, size_xyz), placed
        with the parent PRE transform reconstructed from its split children.
        An AABB is only a broad-phase test: separating axes of the affine
        parallelepipeds reject false overlaps introduced by rotation/shear.
        Face/edge contact alone is not an overlap.
        """
        boxes = {}
        for setup, tile in originals.items():
            matrix = np.asarray(pre_transforms[setup], dtype=float)
            half_size = np.asarray(tile.size_xyz, dtype=float) / 2
            center = _apply_transform(half_size[None, :], matrix)[0]
            edges = (matrix[:3, :3] * half_size).T
            normals = np.cross(edges[[1, 2, 0]], edges[[2, 0, 1]])
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            boxes[setup] = (center, edges, normals, np.abs(edges).sum(axis=0))
        allowed = set()
        for a, b in itertools.combinations(sorted(boxes), 2):
            ca, ea, na, ha = boxes[a]
            cb, eb, nb, hb = boxes[b]
            tolerance = 64 * np.finfo(float).eps * max(
                1.0, float(np.max(np.abs(ca))), float(np.max(np.abs(cb))),
                float(np.max(ha)), float(np.max(hb)),
            )
            delta = cb - ca
            if np.any(ha + hb - np.abs(delta) <= tolerance):
                continue
            crosses = np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)
            lengths = np.linalg.norm(crosses, axis=1)
            products = (np.linalg.norm(ea, axis=1)[:, None]
                        * np.linalg.norm(eb, axis=1)[None, :]).ravel()
            usable = lengths > 64 * np.finfo(float).eps * products
            axes = np.vstack((na, nb, crosses[usable] / lengths[usable, None]))
            radii = np.abs(ea @ axes.T).sum(axis=0) + np.abs(eb @ axes.T).sum(axis=0)
            if np.all(radii - np.abs(axes @ delta) > tolerance):
                allowed.add((int(a), int(b)))
        return allowed

    @staticmethod
    def _original_point_groups(coordinates, size_xyz):
        """Merge copies of a detection at floating-point roundoff tolerance.

        Splitting can copy a real detection into overlapping children. Do not
        count those copies as additional detections or additional matches.
        This tolerance is for coordinate arithmetic, not spatial clustering.
        """
        if not len(coordinates):
            return np.empty(0, dtype=int), []
        tolerance = 64 * np.finfo(float).eps * max(
            1.0, float(np.max(size_xyz)),
            float(np.max(np.abs(coordinates[np.isfinite(coordinates)])))
            if np.isfinite(coordinates).any() else 1.0,
        )
        parent = np.arange(len(coordinates))

        def root(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        finite = np.flatnonzero(np.isfinite(coordinates).all(axis=1))
        if len(finite):
            pairs = cKDTree(coordinates[finite]).query_pairs(
                tolerance, output_type="ndarray",
            )
            for left, right in pairs:
                a, b = root(int(finite[left])), root(int(finite[right]))
                if a != b:
                    parent[max(a, b)] = min(a, b)
        groups = {}
        for index in range(len(coordinates)):
            groups.setdefault(root(index), []).append(index)
        inverse = np.empty(len(coordinates), dtype=int)
        members = list(groups.values())
        for group, indices in enumerate(members):
            inverse[indices] = group
        return inverse, members

    def _regroup_split_matching_data(self, physical):
        """Convert real child detections/edges into original-tile topology."""
        if str(self.point_label).startswith("splitPoints"):
            raise ValueError(
                "Split QC excludes synthetic splitPoints labels. Set "
                "point_label to the real split label, normally 'beads_split'."
            )
        originals, children, pre = {}, {}, {}
        for tile in physical.tiles:
            child = int(tile.setup)
            old, size, lower, upper = self._split_sources[child]
            old = int(old)
            lower, upper = np.asarray(lower), np.asarray(upper)
            if old not in originals:
                originals[old] = Tile(old, tile.root, np.asarray(size), np.zeros(3))
            children.setdefault(old, []).append(child)
            to_child = np.eye(4)
            to_child[:3, 3] = -lower
            parent_pre = physical.transforms["pre"][child] @ to_child
            if old in pre and not np.allclose(
                pre[old], parent_pre, rtol=1e-10, atol=1e-8,
            ):
                raise ValueError(
                    f"PRE split children of original setup {old} do not share "
                    "one pre-split placement. Supply the pre-solver split XML."
                )
            pre[old] = parent_pre

        allowed_pairs = self._original_geometry_overlaps(originals, pre)

        points, remap, owners = {}, {}, {}
        global_points = {stage: {} for stage in ("pre", "post")}
        copied_points = 0
        for old in sorted(originals):
            coordinates, instances, margins = [], [], []
            for child in sorted(children[old]):
                _, _, lower, upper = self._split_sources[child]
                local = physical.points[child]
                parent_local = local + lower
                coordinates.extend(parent_local)
                instances.extend((child, index) for index in range(len(local)))
                # Prefer the child containing the detection furthest inside
                # its crop. Tie-break by child ID, then row, deterministically.
                edge = np.minimum(parent_local - lower, upper + 1 - parent_local)
                margins.extend(np.min(edge, axis=1))
            coordinates = np.asarray(coordinates, dtype=float).reshape(-1, 3)
            _, groups = self._original_point_groups(
                coordinates, originals[old].size_xyz,
            )
            representatives = []
            for group, indices in enumerate(groups):
                representative = min(
                    indices,
                    key=lambda i: (
                        -margins[i] if np.isfinite(margins[i]) else np.inf,
                        instances[i],
                    ),
                )
                representatives.append(representative)
                for index in indices:
                    remap[instances[index]] = (old, group)
            copied_points += len(coordinates) - len(groups)
            points[old] = coordinates[representatives].reshape(-1, 3)
            owners[old] = [instances[i] for i in representatives]
            for stage in ("pre", "post"):
                global_points[stage][old] = np.asarray([
                    _apply_transform(
                        physical.points[child][row:row + 1],
                        physical.transforms[stage][child],
                    )[0]
                    for child, row in owners[old]
                ], dtype=float).reshape(-1, 3)
            for group, (child, row) in enumerate(owners[old]):
                local = physical.points[child][row]
                child_size = self._split_sources[child][3] - self._split_sources[child][2] + 1
                if not np.isfinite(local).all() or np.any(local < 0) or np.any(local >= child_size):
                    global_points["post"][old][group] = np.nan

        keys, raw_pairs = set(), Counter()
        skipped = Counter(physical.skipped)
        encountered_pairs = set()
        for (a, b), count in physical.raw_pairs.items():
            old_a, old_b = int(self._split_sources[a][0]), int(self._split_sources[b][0])
            if old_a == old_b:
                skipped["within_original_correspondence_rows"] += count
                continue
            pair = tuple(sorted((old_a, old_b)))
            encountered_pairs.add(pair)
            if pair not in allowed_pairs:
                skipped["nonoverlapping_original_correspondence_rows"] += count
                continue
            raw_pairs[pair] += count
        eligible_match_count = 0
        for a, ia, b, ib in physical.keys:
            old_a, point_a = remap[(a, ia)]
            old_b, point_b = remap[(b, ib)]
            if old_a == old_b:
                skipped["within_original_unique_matches"] += 1
                continue
            if old_a > old_b:
                old_a, point_a, old_b, point_b = old_b, point_b, old_a, point_a
            pair = (old_a, old_b)
            encountered_pairs.add(pair)
            if pair not in allowed_pairs:
                skipped["nonoverlapping_original_unique_matches"] += 1
                continue
            eligible_match_count += 1
            keys.add((old_a, point_a, old_b, point_b))
        skipped["copied_real_points_merged"] += copied_points
        skipped["copied_real_matches_merged"] += (
            eligible_match_count - len(keys)
        )
        # A split result is a piecewise placement, not one affine per parent.
        # Only PRE has a parent matrix. Statistics consume global_points.
        data = MatchingData(
            physical.roots, {"pre": pre},
            [originals[old] for old in sorted(originals)], points,
            sorted(keys), raw_pairs, dict(skipped), global_points=global_points,
        )
        # Keep geometry as diagnostics. Like ordinary affine QC, plots include
        # saved real-match pairs only; do not add empty geometric pairs.
        data.original_overlap_pairs = tuple(sorted(allowed_pairs))
        data.excluded_original_pairs = tuple(sorted(encountered_pairs - allowed_pairs))
        print(
            f"Original XML geometry: {len(allowed_pairs)} overlap pairs | "
            f"{len(raw_pairs)} with saved real matches | "
            f"{len(data.excluded_original_pairs)} nonoverlap pairs excluded",
            flush=True,
        )
        return data

    def _build_original_split_images(self, physical, data, statistics):
        """Build a bounded preview, reading each original source only once.

        PRE uses each original affine once. POST uses every solved child
        affine against the same resident parent array. The single 3-D render
        for each stage supplies both XY and XZ, rather than warping twice.
        Only overview images are coarsened; real-point coordinates and all
        numerical QC statistics remain at their existing precision.
        """
        base = np.asarray(self.downsample_xyz, dtype=float)
        raw = self._original_mosaic_footprints(physical, data, np.zeros(3))
        # Bound each source/parent preview to approximately 16M voxels.
        worst = max([float(np.prod(np.ceil(np.asarray(t.size_xyz)/base))) for t in data.tiles]
                    + [float(np.prod(np.ptp(xyz,axis=0)+3))
                       for stage in raw.values() for xyz in stage.values()])
        factor = 2**max(0, int(np.ceil(np.log2(max(1., (worst/16_000_000)**(1/3))))))
        while True:
            all_corners = np.concatenate([xyz/factor for stage in raw.values() for xyz in stage.values()])
            origin = np.floor(all_corners.min(axis=0))-1
            end = np.ceil(all_corners.max(axis=0))+2
            shape_xyz = (end-origin).astype(int)
            if max(int(shape_xyz[0])*int(shape_xyz[1]), int(shape_xyz[0])*int(shape_xyz[2])) <= self.max_canvas_pixels:
                break
            factor *= 2
        step = base*factor
        shapes = {"xy":(int(shape_xyz[1]),int(shape_xyz[0])),
                  "xz":(int(shape_xyz[2]),int(shape_xyz[0]))}
        mosaics = {stage:{plane:np.full(shape,-np.inf,np.float32) for plane,shape in shapes.items()}
                   for stage in ("pre","post")}
        patches = {stage:{plane:{} for plane in shapes} for stage in mosaics}
        footprints = {stage:{setup:xyz/factor-origin for setup,xyz in values.items()}
                      for stage,values in raw.items()}
        view = copy(self)
        view.downsample_xyz = step
        view._prepared_sources, view._sampled_crops = {}, {}
        children = {}
        for child in physical.tiles:
            old,_,lower,_ = self._split_sources[child.setup]
            children.setdefault(int(old),[]).append((child,np.asarray(lower,dtype=float)))
        print(f"Mosaic preview: {len(data.tiles)} original sources | sampling XYZ {step.tolist()} "
              f"| one source read and two 3-D projections per original",flush=True)
        for index,tile in enumerate(data.tiles,1):
            print(f"Render original tile {index}/{len(data.tiles)} | setup {tile.setup}",flush=True)
            source = Tile(tile.setup,tile.root,np.asarray(tile.size_xyz),np.zeros(3))
            DetectionQC._prepare_tile(view,source)
            array = _open_image_level(source.root,source.level,self.s3_anon)
            array = array[::source.stride_zyx[0],::source.stride_zyx[1],::source.stride_zyx[2]]
            if int(np.prod(array.shape,dtype=np.int64)) > 32_000_000:
                raise ValueError("Original mosaic source exceeds the bounded preview size; check image sampling metadata")
            if hasattr(array,"compute"):
                array = array.compute(scheduler="synchronous")
            volume = np.asarray(array,dtype=np.float32)
            del array
            for stage in ("pre","post"):
                placed = footprints[stage][tile.setup]
                start = np.maximum(0,np.floor(placed.min(axis=0)).astype(int)-1)
                stop = np.minimum(shape_xyz,np.ceil(placed.max(axis=0)).astype(int)+2)
                models = []
                entries = [(tile,np.zeros(3),data.transforms["pre"][tile.setup])] if stage=="pre" else [
                    (child,lower,physical.transforms["post"][child.setup]) for child,lower in children[tile.setup]
                ]
                for child,lower,matrix in entries:
                    size = np.asarray(child.size_xyz,dtype=float)
                    corners = np.asarray(list(itertools.product(*[(0.,float(n-1)) for n in size])))
                    canvas = _apply_transform(corners,matrix)/step-origin
                    low = np.maximum(start,np.floor(canvas.min(axis=0)).astype(int)-1)
                    high = np.minimum(stop,np.ceil(canvas.max(axis=0)).astype(int)+2)
                    models.append((np.linalg.inv(matrix),lower,size,low,high))
                projected = _project_original_volume(volume,source,step,origin,models,start,stop)
                for plane,(bounds,mip) in projected.items():
                    a0,a1,b0,b1 = bounds
                    region = mosaics[stage][plane][a0:a1,b0:b1]
                    np.maximum(region,mip,out=region)
                    if "overlaps" in self.checks:
                        patches[stage][plane][tile.setup] = [(bounds,mip)]
                del projected
            del volume
        links,clouds = {},{}
        for stage in mosaics:
            display = {old:xyz/step-origin for old,xyz in statistics.global_points[stage].items()}
            links[stage] = tuple(np.asarray([
                display[key[end]][key[end+1]] for key in statistics.valid_keys
            ],dtype=float).reshape(-1,3) for end in (0,2))
            clouds[stage] = [(tile.setup,display[tile.setup][sorted(statistics.matched_ids[tile.setup])])
                             for tile in data.tiles]
        images = MatchingImages(origin,shapes,{"pre":{},"post":{}},mosaics,clouds,links,None)
        images.original_footprints = footprints
        images.downsample_xyz = step
        images.original_data, images.original_statistics = data,statistics
        return OriginalSplitImages(images,patches)

    def _save_original_split_mosaic(self, data, statistics, images):
        """The ordinary PRE/POST XY/XZ mosaic, with original-tile bounds."""
        return self._save_original_tile_mosaic(
            data, statistics, images, images.original_footprints,
        )

    @staticmethod
    def _original_pair_crop(patches, a, b, left, right, dimensions, shape):
        """Crop to the projected parent overlap and its real matched points."""
        bounds = []
        for old in (a, b):
            entries = patches.get(old, [])
            if entries:
                boxes = np.asarray([entry[0] for entry in entries])
                bounds.append(np.array([
                    boxes[:, 0].min(), boxes[:, 1].max(),
                    boxes[:, 2].min(), boxes[:, 3].max(),
                ]))
        regions = []
        if len(bounds) == 2:
            overlap = np.array([
                max(bounds[0][0], bounds[1][0]), min(bounds[0][1], bounds[1][1]),
                max(bounds[0][2], bounds[1][2]), min(bounds[0][3], bounds[1][3]),
            ])
            if overlap[1] > overlap[0] and overlap[3] > overlap[2]:
                regions.append(overlap)
        if len(left):
            locations = np.concatenate((left, right))[:, dimensions]
            regions.append(np.array([
                np.floor(locations[:, 1].min()) - 4, np.ceil(locations[:, 1].max()) + 5,
                np.floor(locations[:, 0].min()) - 4, np.ceil(locations[:, 0].max()) + 5,
            ]))
        if not regions:
            regions = bounds or [np.array([0, shape[0], 0, shape[1]])]
        regions = np.asarray(regions)
        r0 = max(0, int(regions[:, 0].min()))
        r1 = min(shape[0], int(regions[:, 1].max()))
        c0 = max(0, int(regions[:, 2].min()))
        c1 = min(shape[1], int(regions[:, 3].max()))
        if r1 <= r0 or c1 <= c0:
            return 0, 1, 0, 1
        return r0, r1, c0, c1

    @staticmethod
    def _compose_original_crop(entries, crop):
        r0, r1, c0, c1 = crop
        canvas = np.full((r1 - r0, c1 - c0), -np.inf, np.float32)
        for (a0, a1, b0, b1), patch in entries:
            y0, y1, x0, x1 = max(a0, r0), min(a1, r1), max(b0, c0), min(b1, c1)
            if y1 > y0 and x1 > x0:
                area = canvas[y0 - r0:y1 - r0, x0 - c0:x1 - c0]
                np.maximum(area, patch[y0 - a0:y1 - a0, x0 - b0:x1 - b0], out=area)
        return canvas

    def _save_original_split_overlaps(self, statistics, rendered):
        """Page original pairs, never split-child pairs or Z split layers."""
        images, patches = rendered.images, rendered.patches
        rows = statistics.pair_rows
        per_page = self.original_overlaps_per_page
        paths = {}
        for page, start in enumerate(range(0, len(rows), per_page), 1):
            selected = rows[start:start + per_page]
            figure = Figure(figsize=(18, 3.2 * len(selected) + 1.3), dpi=140)
            FigureCanvasAgg(figure)
            path = _join_uri(self.output_path, f"matching_original_overlaps_{page:03d}.png")
            try:
                axes = figure.subplots(len(selected), 4, squeeze=False)
                for row_index, row in enumerate(selected):
                    a, b = int(row["setup_a"]), int(row["setup_b"])
                    ids = np.asarray(statistics.pair_indices.get((a, b), []), dtype=int)
                    display_ids = ids
                    if self.max_plot_links is not None and len(ids) > self.max_plot_links:
                        display_ids = ids[np.linspace(0, len(ids) - 1, self.max_plot_links, dtype=int)]
                    for plane_index, plane in enumerate(("xy", "xz")):
                        dimensions = (0, 1) if plane == "xy" else (0, 2)
                        crops, pair_images = {}, {}
                        for stage in ("pre", "post"):
                            left, right = images.links[stage]
                            crop = self._original_pair_crop(
                                patches[stage][plane], a, b, left[ids], right[ids],
                                dimensions, images.shapes[plane],
                            )
                            crops[stage] = crop
                            pair_images[stage] = [self._compose_original_crop(
                                patches[stage][plane].get(old, []), crop,
                            ) for old in (a, b)]
                        low, high = self._display_range([
                            array for arrays in pair_images.values() for array in arrays
                        ])
                        for stage_index, stage in enumerate(("pre", "post")):
                            axis = axes[row_index, 2 * plane_index + stage_index]
                            r0, r1, c0, c1 = crops[stage]
                            channels = []
                            for array in pair_images[stage]:
                                channels.append(np.where(
                                    np.isfinite(array), np.clip((array - low) / (high - low), 0, 1), 0,
                                ))
                            cyan, magenta = channels
                            rgb = np.stack((magenta, cyan, np.maximum(cyan, magenta)), axis=-1)
                            axis.imshow(rgb, origin="lower", extent=(c0 - 0.5, c1 - 0.5, r0 - 0.5, r1 - 0.5))
                            left, right = images.links[stage]
                            segments = np.stack((left[display_ids][:, dimensions], right[display_ids][:, dimensions]), axis=1)
                            axis.add_collection(LineCollection(segments, colors="yellow", linewidths=0.5, alpha=0.6))
                            mean = row[f"{stage}_mean_xml_units"]
                            error = "unavailable" if mean is None else f"{mean:.3g}"
                            axis.set_title(
                                f"{a}–{b} | {stage.upper()} {plane.upper()}\n"
                                f"{len(ids):,} real matches | mean 3D error {error}", fontsize=9,
                            )
                            axis.set(xlim=(c0 - 0.5, c1 - 0.5), ylim=(r0 - 0.5, r1 - 0.5))
                            axis.set_axis_off()
                figure.suptitle(
                    f"Original tile overlaps | page {page} | real labels only\n"
                    "Cyan/magenta: original tile projections assembled from solved children; "
                    "yellow: real matches",
                    fontsize=11,
                )
                figure.tight_layout(rect=(0, 0, 1, 1 - 0.8 / (3.2 * len(selected) + 1.3)))
                with self._open(path, "wb") as stream:
                    figure.savefig(stream, format="png")
            finally:
                figure.clear()
            paths[f"original_pairs_{page:03d}"] = path
        return paths

    def _run_original_split_qc(self):
        print("\n=== SPLIT MATCHING QC: ORIGINAL TILE PAIRS / REAL MATCHES ===")
        if str(self.point_label).startswith("splitPoints"):
            raise ValueError("Synthetic splitPoints labels cannot be used for real-match QC")
        physical = self._load_matching_data()
        data = self._regroup_split_matching_data(physical)
        statistics = self._calculate_matching_statistics(data)
        inputs = dict(
            pair_rows=statistics.pair_rows, pair_indices=statistics.pair_indices,
            valid_keys=statistics.valid_keys, global_points=statistics.global_points,
        )
        # These existing numerical plotters now receive original topology.
        # Their ordinary layout avoids creating one output per child Z layer.
        plotter = copy(self)
        plotter.split = False
        scale_paths, deformation_paths = None, None
        if "baseline" in self.checks:
            plotter._plot_fitting_baseline(**inputs, reference_error=None)
        if "scale" in self.checks:
            scale_paths = plotter._plot_split_scale_qc(
                **inputs, points=data.points, tiles=data.tiles,
                pre_transforms=data.transforms["pre"],
                split_grids=((2, 2, 2), (4, 4, 4)), holdout_grid=(8, 8, 8),
                cv_folds=4, min_train=8, min_test=8, min_coverage=0.5,
                smoothing=0.02, max_rbf_points=300, seed=0,
                reference_error=None, distance_label="XML coordinate units",
            )
        if "deformation" in self.checks:
            deformation_paths = plotter._plot_deformation_qc(**inputs)
        rendered, mosaic_path, shown, quality_paths = None, None, 0, {}
        if {"mosaic", "overlaps"}.intersection(self.checks):
            rendered = self._build_original_split_images(physical, data, statistics)
            if "overlaps" in self.checks:
                quality_paths = self._save_original_split_overlaps(statistics, rendered)
            if "mosaic" in self.checks:
                mosaic_path, shown = self._save_original_split_mosaic(data, statistics, rendered.images)
        summary = self._matching_summary(
            data, statistics, rendered.images if rendered else None,
            scale_qc_paths=scale_paths, quality_grid_paths=quality_paths,
            outlier_rows=[], outlier_image_path=None, mosaic_path=mosaic_path, shown=shown,
        )
        summary.update(
            overlap_grouping="original_setup_pairs",
            mosaic_downsample_xyz=(rendered.images.downsample_xyz.tolist() if rendered is not None else None),
            plotted_pair_policy="saved_real_match_pairs_only",
            synthetic_label_rule="label.startswith('splitPoints')",
            real_point_label=self.point_label,
            split_tile_count=len(physical.tiles), original_tile_count=len(data.tiles),
            original_overlap_pair_count=len(data.original_overlap_pairs),
            original_overlap_pairs=[list(pair) for pair in data.original_overlap_pairs],
            original_overlap_pairs_without_real_matches=[
                list(pair) for pair in data.original_overlap_pairs
                if pair not in statistics.pair_counts
            ],
            excluded_original_nonoverlap_pairs=[list(pair) for pair in data.excluded_original_pairs],
            overlap_geometry="positive_volume_intersection_of_original_PRE_XML_affine_tile_volumes",
            point_identity="original coordinates; copies merged at floating-point roundoff tolerance",
            copied_point_placement="most interior available child; ties by child setup ID",
            placement="per_point_full_composed_split_child_transforms",
            comparison_note=(
                "PRE/POST evaluate the same real saved matches, restricted to original PRE XML overlaps. "
                "Synthetic labels and links within one original tile are excluded. "
                "Copies in overlapping children are counted once. "
                "Plots include saved real-match pairs only, matching ordinary affine QC; "
                "empty geometric pairs are recorded separately in the summary."
            ),
        )
        if "deformation" in self.checks:
            summary["deformation_qc_paths"] = deformation_paths
        return summary
