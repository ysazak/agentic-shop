from pydantic import BaseModel


class QueryRequestSchema(BaseModel):
    product_id: int | None = None
    user_query: str
