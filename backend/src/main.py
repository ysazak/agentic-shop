from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.staticfiles import StaticFiles

from src.config.ai import create_ai_services
from src.config.config import settings
from src.database import Session, engine
from src.logging import logger
from src.middleware.user_middleware import add_user_id_to_request
from src.repository import PersonalizedProductRepository
from src.repository.embeddings import check_embedding_model
from src.routes import agents, products, reset, reviews, users


class CachedStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def setup_tracing() -> None:
    """Send LLM traces to Phoenix. Optional: the app itself does not need Phoenix."""
    if not settings.PHOENIX_COLLECTOR_ENDPOINT:
        return
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register

    tracer_provider = register(
        project_name=settings.PHOENIX_PROJECT_NAME,
        endpoint=settings.PHOENIX_COLLECTOR_ENDPOINT,
        batch=True,
        verbose=False,
        set_global_tracer_provider=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    logger.info("Sending traces to %s", settings.PHOENIX_COLLECTOR_ENDPOINT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with Session() as db:
        await check_embedding_model(db)
        await PersonalizedProductRepository(db).fail_interrupted()
    setup_tracing()
    app.state.ai = create_ai_services()
    logger.info("Using %s and %s", settings.LLM_MODEL, settings.EMBEDDING_MODEL)
    yield
    await engine.dispose()


def custom_openapi():
    """
    Generates a custom OpenAPI schema for the FastAPI application.

    If the schema is already generated and cached in `app.openapi_schema`, it returns that.
    Otherwise, it generates a new schema using FastAPI's `get_openapi`, adds a custom header
    (`X-User-Id`) as a required parameter to all endpoints, and stores it back in
    `app.openapi_schema` for reuse.

    The custom header is useful for emulating user session.
    """
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    # Define the custom header
    custom_header = {
        "name": "X-User-Id",
        "in": "header",
        "required": True,
        "description": "Simulates a user session by passing a user ID in the header.",
        "schema": {"type": "integer"},
    }
    # Add the custom header to all paths
    for path in openapi_schema["paths"].values():
        for method in path:
            path[method].setdefault("parameters", [])
            path[method]["parameters"].append(custom_header)
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app = FastAPI(
    title="AgenticShop",
    description="API of the AgenticShop demo",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.openapi = custom_openapi
app.middleware("http")(add_user_id_to_request)
app.include_router(products.router, prefix="/api/v1")
app.include_router(reviews.router, prefix="/api/v1")
app.include_router(agents.router, prefix="/api/v1")
app.include_router(users.router, prefix="/api/v1")
app.include_router(reset.router, prefix="/api/v1")


@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok"}


app.mount("/data", CachedStaticFiles(directory="data"), name="data")
