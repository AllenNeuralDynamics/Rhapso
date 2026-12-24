import zarr
import numpy as np
import dask.array as da
import s3fs

"""
Image Reader loads and downsamples Zarr and TIFF OME data
"""


def custom_bio_tiff_image(file_path):
    """
    Open a TIFF through bioio, exposing the reader's metadata properties.

    bioio is imported here rather than at module scope, and the subclass is built on
    demand, so reading Zarr does not require a tiff reader to be installed. It used to:
    `class CustomBioImage(BioImage)` at module level made bioio a hard import for every
    consumer of this module, including the Zarr-only paths.
    """
    from bioio import BioImage
    import bioio_tifffile

    class CustomBioImage(BioImage):
        @property
        def standard_metadata(self):
            return self.reader.standard_metadata

        @property
        def scale(self):
            return self.reader.scale

        @property
        def time_interval(self):
            return self.reader.time_interval

        @property
        def dimension_properties(self):
            return self.reader.dimension_properties

    return CustomBioImage(file_path, reader=bioio_tifffile.Reader)

class ImageReader:
    def __init__(self, file_type):
        self.file_type = file_type

    def downsample(self, arr, axis):
        """
        Reduce size by 2 along `axis` by averaging adjacent elements
        """
        s0 = [slice(None)] * arr.ndim
        s1 = [slice(None)] * arr.ndim
        s0[axis] = slice(0, None, 2)
        s1[axis] = slice(1, None, 2)

        a0 = arr[tuple(s0)]
        a1 = arr[tuple(s1)]

        len1 = a1.shape[axis]
        s0c = [slice(None)] * a0.ndim
        s0c[axis] = slice(0, len1)
        a0 = a0[tuple(s0c)]

        return (a0 + a1) * 0.5

    def interface_downsampling(self, data, dsxy, dsz):
        """
        Downsample a 3D volume by powers of two by repeatedly halving along each axis
        """
        # Process X dimension
        f = dsxy
        while f > 1:
            data = self.downsample(data, axis=0)  
            f //= 2
        
        # Process Y dimension
        f = dsxy
        while f > 1:
            data = self.downsample(data, axis=1)  
            f //= 2
        
        # Process Z dimension
        f = dsz
        while f > 1:
            data = self.downsample(data, axis=2)  
            f //= 2
        
        return data

    def open_zarr_array(self, file_path, storage_options=None):
        """
        Open a Zarr array, trying v3 then v2 stores and credentialed then anonymous access.

        Extracted so other stages can reuse the same fallback chain instead of
        reimplementing it -- see Rhapso/matching/tile_volume_reader.py.

        `storage_options` is merged into the fsspec options. It is what lets a virtual
        store be opened: an fsspec "reference" URL needs remote_protocol/remote_options
        naming where the referenced chunks actually live, which cannot be inferred from
        the URL alone.
        """
        full_path = str(file_path).rstrip("/")
        root_path = full_path.replace("s3://", "", 1)

        def open_zarr(anon):
            options = {"anon": anon}

            if storage_options:
                options.update(storage_options)

            # Zarr v3 path
            if hasattr(zarr.storage, "FsspecStore"):
                store = zarr.storage.FsspecStore.from_url(
                    full_path,
                    storage_options=options,
                    read_only=True,
                )
                return zarr.open(store, mode="r")

            # Zarr v2 path
            s3 = s3fs.S3FileSystem(anon=anon)
            store = s3fs.S3Map(root=root_path, s3=s3, check=False)
            return zarr.open(store, mode="r")

        try:
            return open_zarr(anon=False)
        except Exception:
            return open_zarr(anon=True)

    def open_tiff_stack(self, file_path):
        """
        Open a TIFF as a dask stack. Extracted alongside open_zarr_array for reuse.
        """
        return custom_bio_tiff_image(file_path).get_dask_stack()

    def fetch_image_data(self, record, dsxy, dsz):
        """
        Loads image chunk, downsamples it, and sub_chunks based on predefined intervals.
        """
        view_id = record['view_id']
        file_path = record['file_path']
        interval_key = record['interval_key']
        offset = record['offset']
        lower_bound = record['lb']

        # Create image pathways using Dask
        if self.file_type == "tiff":
            dask_array = self.open_tiff_stack(file_path)[0, 0, 0, :, :, :]

        elif self.file_type == "zarr":
            zarr_array = self.open_zarr_array(file_path)
            dask_array = da.from_zarr(zarr_array)[0, 0, :, :, :]

        # Transpose from zyx to xyz
        dask_array = dask_array.astype(np.float32)
        dask_array = dask_array.transpose()

        # Downsample Dask array
        downsampled_stack = self.interface_downsampling(dask_array, dsxy, dsz)

        # Get lower and upper bounds
        lb = list(interval_key[0])
        ub = list(interval_key[1])

        # Load image chunk into mem
        downsampled_image_chunk = downsampled_stack[lb[0]:ub[0]+1, lb[1]:ub[1]+1, lb[2]:ub[2]+1].compute()
    
        interval_key = (
            tuple(lb),
            tuple(ub),
            tuple((ub[0] - lb[0]+1, ub[1] - lb[1]+1, ub[2] - lb[2]+1))  
        )

        return view_id, interval_key, downsampled_image_chunk, offset, lower_bound

    def run(self, metadata_df, dsxy, dsz):
        """
        Executes the entry point of the script.
        """
        return self.fetch_image_data(metadata_df, dsxy, dsz)

