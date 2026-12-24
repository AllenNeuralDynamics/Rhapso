from Rhapso.pipelines.ray.r2r import R2R

# Done
# moving_root = "s3://aind-open-data/HCR_823476-s5-ls2_2025-12-17_00-00-00_processed_2026-01-02_21-56-24/image_tile_fusing/fused/channel_488.zarr" 
# fixed_root = "s3://aind-open-data/HCR_823476-s5-ls2_2025-12-24_00-00-00_processed_2026-01-03_01-30-29/image_tile_fusing/fused/channel_488.zarr"

# Hard - not done
# fixed_root = "s3://aind-open-data/HCR_831990-s3-r2_2026-06-04_00-00-00_processed_2026-06-23_23-57-50/fusion/ch_488/fused.zarr"
# moving_root = "s3://aind-open-data/HCR_831990-s3-ls2_2026-05-28_00-00-00_processed_2026-05-30_03-10-11/fusion/ch_405/fused.zarr" 

# Subset of rounds
# fixed_root = "s3://aind-scratch-data/sean.fite/r2r/HCR_831990/pair2/488-s5-r2/fused.zarr"
# moving_root = "s3://aind-scratch-data/sean.fite/r2r/HCR_831990/pair2/405-s5-ls2/fused.zarr"

fixed_root = "s3://aind-open-data/HCR_831990-s5-r2_2026-06-23_00-00-05_processed_2026-06-28_18-56-21/fusion/ch_488/fused.zarr"
moving_root = "s3://aind-open-data/HCR_831990-s5-ls2_2026-06-09_00-00-00_processed_2026-06-11_07-29-32/fusion/ch_405/fused.zarr"
 
output_dir = "s3://aind-scratch-data/sean.fite/r2r/HCR_831990/pair2"
alignment_config = "Rhapso/pipelines/ray/param/r2r/HCR_831990-s5.yml"
block_shape_zyx = (128, 256, 256)
field_level = 1
output_level = 0

pipeline = R2R(fixed_root, moving_root, output_dir, alignment_config, block_shape_zyx, field_level, output_level)
pipeline.run()

