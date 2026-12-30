from abc import ABC, abstractmethod
from typing import TypeVar

T = TypeVar("T")
ID = TypeVar("ID")


class BaseRepository[T, ID](ABC):
    """
    A base repository interface to be implemented by other repository classes.
    """

    @abstractmethod
    async def get_by_id(self, id: ID) -> T | None:
        """
        Retrieve an entity by its ID.
        """

    @abstractmethod
    async def get_all(self) -> list[T]:
        """
        Retrieve all entities.
        """

    @abstractmethod
    async def add(self, entity: T) -> T:
        """
        Add a new entity.
        """

    @abstractmethod
    async def update(self, id: ID, entity: T) -> T | None:
        """
        Update an existing entity by its ID.
        """

    @abstractmethod
    async def delete(self, id: ID) -> bool:
        """
        Delete an entity by its ID.
        """

    @abstractmethod
    async def exists(self, id: ID) -> bool:
        """
        Check if an entity exists by its ID.
        """
