from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, ForeignKey, Integer, String, Text

from src.config.config import settings

from .base import Base


class ProductEmbedding(Base):
    __tablename__ = "product_embeddings"

    product_id = Column(Integer, ForeignKey("products.id", ondelete="CASCADE"), primary_key=True)
    category = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    model = Column(String, nullable=False)
    embedding = Column(Vector(settings.EMBEDDING_DIMS), nullable=False)


class ReviewEmbedding(Base):
    __tablename__ = "review_embeddings"

    review_id = Column(
        Integer, ForeignKey("product_reviews.id", ondelete="CASCADE"), primary_key=True
    )
    product_id = Column(
        Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    content = Column(Text, nullable=False)
    model = Column(String, nullable=False)
    embedding = Column(Vector(settings.EMBEDDING_DIMS), nullable=False)
