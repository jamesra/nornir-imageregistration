from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray


class IGrid(ABC):

    @property
    @abstractmethod
    def cell_size(self) -> NDArray[np.integer]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def grid_dims(self) -> NDArray[np.integer]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def grid_spacing(self) -> NDArray[np.integer]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def coords(self) -> NDArray[np.integer]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def TargetPoints(self) -> NDArray[np.floating]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def SourcePoints(self) -> NDArray[np.floating]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def source_shape(self) -> NDArray[np.integer]:
        raise NotImplementedError()

    @property
    def axis_points(self) -> list[NDArray[np.floating]]:
        """The points along the axis, in source space, where the grid lines intersect the axis"""
        raise NotImplementedError()

    @abstractmethod
    def WithTargetPoints(self, target_points: NDArray[np.floating]) -> Self:
        """Return a copy on this same source lattice whose TargetPoints are *target_points*."""
        raise NotImplementedError()
