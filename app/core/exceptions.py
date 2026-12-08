"""Custom application exceptions and global FastAPI exception handlers."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for all expected application errors."""

    status_code: int = 500
    error_code: str = "internal_error"
    default_message: str = "An unexpected error occurred."

    def __init__(self, message: str | None = None, *, details: Any = None) -> None:
        self.message = message or self.default_message
        self.details = details
        super().__init__(self.message)


class UnsupportedFileTypeError(AppError):
    status_code = 415
    error_code = "unsupported_file_type"
    default_message = "Unsupported file type. Only PDF and TXT files are accepted."


class FileTooLargeError(AppError):
    status_code = 413
    error_code = "file_too_large"
    default_message = "The uploaded file is too large."


class EmptyDocumentError(AppError):
    status_code = 422
    error_code = "empty_document"
    default_message = "The document contains no extractable text."


class PDFExtractionError(AppError):
    status_code = 422
    error_code = "pdf_extraction_failed"
    default_message = "Failed to extract text from the PDF."


class TextDecodingError(AppError):
    status_code = 422
    error_code = "text_decoding_failed"
    default_message = "The text file could not be decoded. Please upload UTF-8 or UTF-16 text."


class EmbeddingError(AppError):
    status_code = 500
    error_code = "embedding_failed"
    default_message = "Failed to generate embeddings."


class LLMError(AppError):
    status_code = 502
    error_code = "llm_error"
    default_message = "The language model request failed."


class LLMTimeoutError(LLMError):
    status_code = 504
    error_code = "llm_timeout"
    default_message = "The language model did not respond in time."


class VectorStoreError(AppError):
    status_code = 503
    error_code = "vector_store_error"
    default_message = "The vector database is unavailable or the operation failed."


class DatabaseError(AppError):
    status_code = 503
    error_code = "database_error"
    default_message = "The database is unavailable or the operation failed."


class RedisMemoryError(AppError):
    status_code = 503
    error_code = "redis_error"
    default_message = "The conversation memory store is unavailable."


class InvalidBookingError(AppError):
    status_code = 422
    error_code = "invalid_booking"
    default_message = "The booking details are invalid."


class InvalidRequestError(AppError):
    status_code = 400
    error_code = "invalid_request"
    default_message = "The request is invalid."


class DocumentNotFoundError(AppError):
    status_code = 404
    error_code = "document_not_found"
    default_message = "The requested document was not found."


def _error_body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    """Build the single JSON error shape used by every error response."""
    error: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"error": error}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers to the application."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        level = logging.ERROR if exc.status_code >= 500 else logging.WARNING
        logger.log(
            level, "%s: %s (%s %s)", exc.error_code, exc.message, request.method, request.url.path
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.error_code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_body(
                "validation_error",
                "Request validation failed.",
                jsonable_encoder(exc.errors()),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body("http_error", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback, but never leak internals to the client.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=_error_body("internal_error", "An unexpected error occurred."),
        )
