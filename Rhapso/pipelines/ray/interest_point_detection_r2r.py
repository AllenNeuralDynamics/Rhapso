from Rhapso.data_prep.xml_to_dataframe import XMLToDataFrame
from Rhapso.detection.view_transform_models import ViewTransformModels
from Rhapso.detection.overlap_detection import OverlapDetection
from Rhapso.detection.metadata_builder import MetadataBuilder
from Rhapso.detection.image_reader import ImageReader
from Rhapso.detection.difference_of_gaussian_raw_intensity import DifferenceOfGaussianRawIntensity
from Rhapso.detection.advanced_refinement import AdvancedRefinement
from Rhapso.detection.points_validation import PointsValidation
from Rhapso.detection.save_interest_points import SaveInterestPoints
import boto3
import ray
from botocore import UNSIGNED
from botocore.config import Config

# This class implements the interest point detection pipeline

class InterestPointDetectionR2R:
    def __init__(self, dsxy, dsz, min_intensity, max_intensity, sigma, raw_threshold, filtered_threshold, background, sigma_ratio, 
                 min_distance, file_type, xml_file_path, image_file_prefix, xml_output_file_path, n5_output_file_prefix, 
                 combine_distance, chunks_per_bound, max_spots, median_filter, overlap_only):
        self.dsxy = dsxy
        self.dsz = dsz
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        self.sigma = sigma
        self.raw_threshold = raw_threshold
        self.filtered_threshold = filtered_threshold
        self.background = background
        self.sigma_ratio = sigma_ratio
        self.min_distance = min_distance
        self.file_type = file_type
        self.xml_file_path = xml_file_path
        self.image_file_prefix = image_file_prefix
        self.xml_output_file_path = xml_output_file_path
        self.n5_output_file_prefix = n5_output_file_prefix
        self.combine_distance = combine_distance
        self.chunks_per_bound = chunks_per_bound
        self.max_spots = max_spots
        self.median_filter = median_filter
        self.overlap_only = overlap_only

    def detection(self):
        print("Starting Interest Point Detection")

        # Get XML file
        if self.xml_file_path.startswith("s3://"):
            no_scheme = self.xml_file_path.replace("s3://", "", 1)
            bucket, key = no_scheme.split("/", 1)
            last_error = None

            for config in [None, Config(signature_version=UNSIGNED)]:
                try:
                    s3 = boto3.client("s3", config=config) if config else boto3.client("s3")
                    response = s3.get_object(Bucket=bucket, Key=key)
                    xml_file = response["Body"].read().decode("utf-8")
                    break
                except Exception as e:
                    last_error = e
            else:
                raise last_error
        else:  
            with open(self.xml_file_path, "r", encoding="utf-8") as f:
                xml_file = f.read()

        # Load XML data into dataframes         
        processor = XMLToDataFrame(xml_file)
        dataframes = processor.run()

        # Create view transform matrices 
        create_models = ViewTransformModels(dataframes)
        view_transform_matrices = create_models.run()

        # Use view transform matrices to find areas of overlap
        overlap_detection = OverlapDetection(view_transform_matrices, dataframes, self.dsxy, self.dsz, self.image_file_prefix, 
                                             self.file_type, self.overlap_only)
        overlapping_area, new_dsxy, new_dsz, level, max_interval_size, mip_map_downsample = overlap_detection.run()

        # Implement image chunking strategy as list of metadata 
        metadata_loader = MetadataBuilder(dataframes, overlapping_area, self.image_file_prefix, self.file_type, new_dsxy, new_dsz, 
                                          self.chunks_per_bound, self.sigma, level)
        image_chunk_metadata = metadata_loader.run()

        # Use Ray to distribute peak detection to image chunking metadata 
        @ray.remote
        def process_peak_detection_task(chunk_metadata, new_dsxy, new_dsz, min_intensity, max_intensity, sigma,
                                        median_filter, mip_map_downsample, background, sigma_ratio, min_distance, 
                                        raw_threshold, filtered_threshold):
            try:
                difference_of_gaussian = DifferenceOfGaussianRawIntensity(min_intensity, max_intensity, sigma, median_filter, 
                                                                          mip_map_downsample, background, sigma_ratio, min_distance, 
                                                                          raw_threshold, filtered_threshold)
                image_fetcher = ImageReader(self.file_type)
                view_id, interval, image_chunk, offset, lb = image_fetcher.run(chunk_metadata, new_dsxy, new_dsz)
                interest_points = difference_of_gaussian.run(image_chunk, offset, lb)
            
                return {
                    'view_id': view_id,
                    'interval_key': interval,
                    'interest_points': interest_points['interest_points'],
                    'intensities': interest_points['intensities'],
                    'peak_scores': interest_points['peak_scores'],
                    'contexts': interest_points['contexts'],
                }
            except Exception as e:
                return {'error': str(e), 'view_id': chunk_metadata.get('view_id', 'unknown')}

        # Submit tasks to Ray
        futures = [process_peak_detection_task.remote(chunk_metadata, new_dsxy, new_dsz, self.min_intensity, self.max_intensity, 
                                                      self.sigma, self.median_filter, mip_map_downsample, self.background, self.sigma_ratio, 
                                                      self.min_distance, self.raw_threshold, self.filtered_threshold)
            for chunk_metadata in image_chunk_metadata
        ]

        # Gather and process results
        results = ray.get(futures)
        final_peaks = [r for r in results if 'error' not in r]

        # Consolidate points and filter overlap duplicates using kd tree
        advanced_refinement = AdvancedRefinement(final_peaks, self.combine_distance, dataframes, overlapping_area, max_interval_size, self.max_spots)
        consolidated_data = advanced_refinement.run()

        # Print points metrics / validation tools
        points_validation = PointsValidation(consolidated_data)
        points_validation.run()

        # Save final interest points
        save_interest_points = SaveInterestPoints(dataframes, consolidated_data, self.xml_file_path, self.xml_output_file_path, self.n5_output_file_prefix, 
                                                  self.dsxy, self.dsz, self.min_intensity, self.max_intensity, self.sigma, self.raw_threshold)
        save_interest_points.run()
        print("Interest Point Detection is Done")
    
    def run(self):
        self.detection()


# # DEBUG - to step through DOG
# final_peaks = []
# for chunk_metadata in image_chunk_metadata:
#     difference_of_gaussian = DifferenceOfGaussianRawIntensity(self.min_intensity, self.max_intensity, self.sigma, self.median_filter, 
#                                                                     mip_map_downsample, self.background, self.sigma_ratio, self.min_distance, 
#                                                                     self.raw_threshold, self.filtered_threshold)
#     image_fetcher = ImageReader(self.file_type)

#     view_id, interval, image_chunk, offset, lb = image_fetcher.run(chunk_metadata, new_dsxy, new_dsz)
#     interest_points = difference_of_gaussian.run(image_chunk, offset, lb)

#     final_peaks.append({
#         'view_id': view_id,
#         'interval_key': interval,
#         'interest_points': interest_points['interest_points'],
#         'intensities': interest_points['intensities'],
#         'peak_scores': interest_points['peak_scores'],
#         'contexts': interest_points['contexts'],
#     })
