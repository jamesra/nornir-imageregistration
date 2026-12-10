"""
Created on Feb 21, 2014

@author: u0490822
"""

from collections.abc import Sequence
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

try:
    import cupy as cp
except ModuleNotFoundError:
    import nornir_imageregistration.cupy_thunk as cp
except ImportError:
    import nornir_imageregistration.cupy_thunk as cp

import nornir_imageregistration
import nornir_imageregistration.phasecorrelation
from nornir_imageregistration.transforms.base import IDiscreteTransform, ITransformTranslation
from nornir_shared import prettyoutput


class Tile:
    """
    A combination of a transform and a path to an image on disk.  Image will be loaded on demand.
    When serialized with __getstate__ the image and any large data objects will not be serialized
    to facilitate marshaling the object to another processs in an efficient manner.

    """

    __nextID: int = 0  # Next generated unique ID for a tile
    _ID: int  # Unique identifier for the tile
    _transform: nornir_imageregistration.ITransform  # The transform for the tile
    _source_bounding_box: nornir_imageregistration.Rectangle | None
    _target_bounding_box: nornir_imageregistration.Rectangle | None
    _image: NDArray | None  # The image data
    _paddedimage: NDArray[np.floating] | None  # The padded image data used for registration
    _image_size: NDArray | None  # Size of the image.  It may not match the dimensions of the Source Space if the image is downsampled.
    _fftimage: NDArray | None  # The FFT of the padded image data
    _imagepath: str | None  # The path to the image data, may be None if an image array is passed to constructor
    _value_scale: float | None  # Fixed divisor for integer pixels (crushed codes, gain applied); None divides by the dtype's maximum
    _shading: tuple[float, ...] | None = None  # Section shade field the crushed codes are divided by (tile_shading); None: none

    @property
    def MappedBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        The bounding rectangle of the source space mapped area.
        Limited to the full-resolution image dimensions if it is a continuous transform
        """
        if self._source_bounding_box is None:
            self._source_bounding_box = self._GetOrCalculateSourceBoundingBox()

        return self._source_bounding_box

    @property
    def FixedBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        The bounding rectangle of the target space mapped area.
        Limited to the full-resolution image dimensions if it is a continuous transform
        """
        if self._target_bounding_box is None:
            self._target_bounding_box = self._GetOrCalculateTargetBoundingBox()

        return self._target_bounding_box

    @property
    def SourceSpaceBoundingBox(self) -> nornir_imageregistration.Rectangle:
        return self.MappedBoundingBox

    @property
    def TargetSpaceBoundingBox(self) -> nornir_imageregistration.Rectangle:
        return self.FixedBoundingBox

    @property
    def FullResolutionImageSize(self) -> Tuple[float, float]:
        dims = self.MappedBoundingBox
        return (float(dims[nornir_imageregistration.iRect.MaxY] - dims[nornir_imageregistration.iRect.MinY]),
                float(dims[nornir_imageregistration.iRect.MaxX] - dims[nornir_imageregistration.iRect.MinY]))

    @property
    def WarpedImageSize(self) -> Tuple[float, float]:
        dims = self.FixedBoundingBox
        return (float(dims[nornir_imageregistration.iRect.MaxY] - dims[nornir_imageregistration.iRect.MinY]),
                float(dims[nornir_imageregistration.iRect.MaxX] - dims[nornir_imageregistration.iRect.MinY]))

    @property
    def Transform(self) -> nornir_imageregistration.ITransform:
        """The spatial transform for this tile"""
        return self._transform

    @Transform.setter
    def Transform(self, val: nornir_imageregistration.ITransform):
        """The spatial transform for this tile"""
        self._transform = val
        # Reset the bounding box of the target and source space
        self._target_bounding_box = None
        self._source_bounding_box = None

    @property
    def Image(self) -> NDArray:
        if self._image is None:
            try:
                assert self._imagepath is not None
                self._image = nornir_imageregistration.LoadImage(self._imagepath,
                                                                 dtype=nornir_imageregistration.default_image_dtype(),
                                                                 value_scale=self._value_scale,
                                                                 crush_gain=self._value_scale is not None,
                                                                 crush_shading=self._shading)
            except IOError:
                prettyoutput.LogErr(f'Unable to load {self._imagepath}')
                raise

        assert self._image is not None
        return self._image

    def ReleaseLoadedImage(self) -> None:
        """
        Drop the decoded image (and the arrays derived from it) when it can be loaded again from ``imagepath``.

        ``Image`` caches for the life of the tile, which on a CuPy backend keeps every tile of a section on the GPU.
        A tile created from an in-memory array keeps it: there is nothing to reload it from.
        """
        if self._imagepath is None:
            return
        self._image = None
        self._paddedimage = None
        self._fftimage = None

    @property
    def ImageSize(self) -> NDArray[np.floating]:
        """
        Size of the image.  It may not match the dimensions of the Source Space
        if the image is downsampled.  Use image_to_source_space_scale to correct.
        """

        if self._image_size is None:
            if self._image is None:
                assert self._imagepath is not None
                self._image_size = np.array(nornir_imageregistration.GetImageSize(self._imagepath), np.int64)
            else:
                self._image_size = np.array(self._image.shape, np.int64)

        assert (isinstance(self._image_size, np.ndarray))
        return self._image_size

    @property
    def PaddedImage(self) -> NDArray:
        """The padded version of the image that can be used for phase correlation"""
        if self._paddedimage is None:
            self._paddedimage = nornir_imageregistration.phasecorrelation.pad_image_for_phase_correlation(self.Image)

        return self._paddedimage

    @property
    def ImagePath(self) -> str | None:
        """
        Path to the image data on disk.  This should be populated, but is rarely
        None for some unit tests if an image array is passed to the constructor
        """
        return self._imagepath

    @property
    def FFTImage(self) -> NDArray:
        if self._fftimage is None:
            self._fftimage = np.fft.rfft2(self.PaddedImage)

        assert self._fftimage is not None
        return self._fftimage

    def PrecalculateImages(self):
        raise NotImplementedError()

    def Assemble(self, distanceImage=None, target_space_scale=None, TargetRegion=None, SingleThreadedInvoke=False):
        """Returns the source image tranformed into the target space"""
        if TargetRegion is None:
            TargetRegion = self.TargetSpaceBoundingBox

        return nornir_imageregistration.assemble_tiles.TransformTile(self,
                                                                     distanceImage=distanceImage,
                                                                     target_space_scale=target_space_scale,
                                                                     TargetRegion=TargetRegion,
                                                                     SingleThreadedInvoke=SingleThreadedInvoke)

    @property
    def ID(self) -> int:
        return self._ID

    def __str__(self):
        return f"{self.ID} : {self.ImagePath}"

    def TranslateTargetSpace(self, offset: NDArray):
        """
        Adjust our target space coordinates by the provided offset.
        Often used to adjust a set of tiles so the target space bounding box has
        an origin at (0,0) for image generation
        """

        if isinstance(self.Transform, ITransformTranslation):
            self.Transform.TranslateFixed(offset)
        if self._target_bounding_box is not None:
            self._target_bounding_box = nornir_imageregistration.Rectangle.translate(self._target_bounding_box, offset)

    def Get_Overlapping_Source_Rect(self,
                                    overlapping_target_rect: nornir_imageregistration.Rectangle) -> nornir_imageregistration.Rectangle:
        """:return: Rectangle describing which region of the tile_obj image is contained in the overlapping_rect from volume space"""
        source_space_points = self.Transform.InverseTransform(overlapping_target_rect.Corners)
        return nornir_imageregistration.BoundingPrimitiveFromPoints(source_space_points)  # type: ignore[return-value]

    def _GetOrCalculateSourceBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        Returns the bounding rectangle of the source space mapped area.
        Limited to the full-resolution image dimensions if it is a continuous transform
        """
        if isinstance(self.Transform, IDiscreteTransform):
            return self.Transform.MappedBoundingBox

        adjusted_image_size = self.ImageSize * self.image_to_source_space_scale
        # image_size = np.array(image_size, dtype=np.int32) * (1.0 / self.source_space_scale)
        return nornir_imageregistration.Rectangle.CreateFromPointAndArea((0, 0), adjusted_image_size)

    def _GetOrCalculateTargetBoundingBox(self) -> nornir_imageregistration.Rectangle:
        """
        Returns the bounding rectangle of the target space mapped area.
        Limited to the full-resolution image dimensions if it is a continuous transform
        """
        if isinstance(self.Transform, IDiscreteTransform):
            return self.Transform.FixedBoundingBox

        source_bbox = self.MappedBoundingBox
        target_bbox_corners = self.Transform.Transform(source_bbox.Corners)
        target_bbox = nornir_imageregistration.Rectangle.CreateBoundingRectangleForPoints(target_bbox_corners)

        return target_bbox

    # def EnsureTileHasMappedBoundingBox(self, cached_tile_shape = None):
    #     '''
    #     If our tile does not have a mapped bounding box, define it using the tile's image dimensions
    #     :param float image_scale: Downsample factor of image files
    #     :param tuple cached_tile_shape: If not None, use these dimensions for the mapped bounding box instead of loading the image to obtain the shape
    #     '''
    #
    #     if self._transform.MappedBoundingBox is None:
    #         if cached_tile_shape is not None: 
    #             mapped_bbox_shape = cached_tile_shape
    #         else:
    #             mapped_bbox_shape = nornir_imageregistration.GetImageSize(self._imagepath)
    #             mapped_bbox_shape = np.array(mapped_bbox_shape, dtype=np.int32) * (1.0 / self.source_space_scale)
    #
    #         self._transform.MappedBoundingBox = nornir_imageregistration.Rectangle.CreateFromPointAndArea((0,0), mapped_bbox_shape)
    #         return mapped_bbox_shape
    #
    #     return None

    def __init__(self, transform: nornir_imageregistration.ITransform,
                 imagepath: str | NDArray,
                 image_to_source_space_scale: float,
                 ID: int | None,
                 value_scale: float | None = None,
                 shading: Sequence[float] | None = None):
        """
        :param transform: The transform object
        :param imagepath: Full path to the image to be transformed.  This can also be a NumPy or CuPy ndarray for testing purposes, but the tile will not marshall across process boundaries.
        :param float image_to_source_space_scale: Multiplier from image pixel coordinates to the transform's source space
        coordinates.  It is the image's downsample factor, so it is >= 1: if downsampled-by-4 images are used and the
        transform is at full resolution, as is customary, this value is 4 (not 0.25).  Required; None raises ValueError.
        :param value_scale: Divide integer pixels by this fixed value when loading instead of the dtype's maximum,
        so every tile keeps the same value unit (crushed codes). The tile's gain from its ``nornir_crush`` chunk is
        applied too, so assembled codes are gain-corrected with gain 1. None divides by the dtype's maximum.
        :param shading: With value_scale, the section's shade field (normalized ``tile_shading`` coefficients) the
        codes are also divided by, evaluated at this image's size (plan ``tile_shading_correction``, phase 2). None,
        the default, applies none.
        """

        if transform is None:
            raise ValueError("transform is None")
        if imagepath is None:
            raise ValueError("imagepath is None")
        if image_to_source_space_scale is None:
            raise ValueError("image_to_source_space_scale is None")
        if image_to_source_space_scale < 1:
            raise ValueError(
                "This might be OK... but images are almost always downsampled.  This exception was added to migrate from old code to this class because at that time all scalars were positive.  For example a downsampled by 4 image must have coordinates multiplied by 4 to match the full-res source space of the transform.")

        self._transform = transform
        self._value_scale = value_scale
        self._shading = None if shading is None or value_scale is None else tuple(float(c) for c in shading)

        if isinstance(imagepath, str):
            self._imagepath = imagepath
            self._image = None
        elif isinstance(imagepath, np.ndarray) or isinstance(imagepath, cp.ndarray):
            self._image = imagepath
            self._imagepath = None
        else:
            raise ValueError("imagepath must be str or ndarray type (NumPy or CuPy)")

        self._paddedimage = None
        self._fftimage = None

        self._source_bounding_box = None
        self._target_bounding_box = None

        self._image_size = None

        self.image_to_source_space_scale = image_to_source_space_scale

        if ID is None:
            self._ID = Tile.__nextID
            Tile.__nextID += 1
        else:
            self._ID = ID

        if not isinstance(self._ID, int):
            raise TypeError("Tile ID must be an integer: {0}".format(ID))

    def __getstate__(self):
        odict = {'_transform': self._transform, '_imagepath': self._imagepath,
                 '_source_bounding_box': self._source_bounding_box, '_target_bounding_box': self._target_bounding_box,
                 'image_to_source_space_scale': self.image_to_source_space_scale, '_image_size': self._image_size,
                 '_ID': self._ID, '_value_scale': self._value_scale, '_shading': self._shading}

        return odict

    def __setstate__(self, dictionary):
        self.__dict__.update(dictionary)
        self._image = None
        self._paddedimage = None
        self._fftimage = None

    def __repr__(self):
        return "%d: %s" % (self._ID, self._imagepath)
