from Rhapso.evaluation.matching_qc import MatchingQC

BASE = "s3://aind-scratch-data/sean.fite/exaSPIM_860971-3"

qc = MatchingQC(
    pre_xml_path=f"{BASE}/rhapso-split.xml",
    post_xml_path=f"{BASE}/rhapso-solver-split-affine.xml",
    alignment_base=BASE,
    image_file_prefix=(
        "s3://aind-open-data/"
        "860971_2026-10-13_15-01-45_processed_2026-10-20_10-33-37/"
        "flatfield_correction/SPIM.ome.zarr/"
    ),
    output_path=f"{BASE}/metrics/matching/split",
    downsample_xyz=(32.0, 32.0, 32.0),
    point_label="beads_split",
    split=True,
    use_ray=True,
)

qc.run()