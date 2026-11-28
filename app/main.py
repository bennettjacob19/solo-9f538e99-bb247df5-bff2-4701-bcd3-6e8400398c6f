"""Dedup API: submit image features, screen the library, consume review tokens."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator

from . import service, vector
from .db import (
    DEFAULT_THRESHOLD,
    connect,
    get_meta,
    get_threshold,
    init_database,
)


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #


class SubmitRequest(BaseModel):
    image_no: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="图号，库内唯一",
        examples=["IMG-2026-0001"],
    )
    vector: list[int] = Field(
        ...,
        min_length=vector.DIM,
        max_length=vector.DIM,
        description="64 个有符号 16 位整数（-32768..32767）组成的特征向量",
    )
    max_readbacks: int = Field(
        ...,
        ge=0,
        le=1_000_000,
        description="本轮最多回读的原向量条数",
        examples=[2],
    )

    @field_validator("image_no")
    @classmethod
    def _strip_image_no(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("image_no must not be blank")
        return value

    @field_validator("vector")
    @classmethod
    def _check_vector(cls, value: list[int]) -> list[int]:
        if len(value) != vector.DIM:
            raise ValueError(f"vector must have exactly {vector.DIM} values")
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("vector values must be integers")
            if item < vector.INT16_MIN or item > vector.INT16_MAX:
                raise ValueError("vector values must fit in signed int16")
        return value


class ContinueRequest(BaseModel):
    max_readbacks: int = Field(
        ...,
        ge=0,
        le=1_000_000,
        description="新一轮最多回读的原向量条数",
        examples=[3],
    )


class RoundReport(BaseModel):
    outcome: str = Field(description="stored | duplicate | pending | already_exists")
    image_no: str
    status: str
    review_token: str | None = Field(
        default=None, description="仅当暂缓入库（pending）时返回，用于续核"
    )
    duplicate_image_no: str | None = Field(
        default=None, description="回读证实距离不超过阈值时给出的重复图号"
    )
    duplicate_distance: float | None = None
    round_no: int
    readback_budget: int = Field(description="本轮允许回读的条数")
    readbacks_this_round: int = Field(description="本轮实际回读的条数")
    total_readbacks: int = Field(description="该次提交累计实际回读条数")
    digest_excluded_this_round: int = Field(description="被 16 字节摘要排除的图数")
    previously_excluded: int = Field(description="前几轮已排除、本轮不再触碰的图数")
    candidates_checked: int = Field(description="本轮参与摘要筛查的图数")
    suspects_found: int = Field(description="摘要无法排除、需要回读的疑似图数")
    suspects_remaining: int = Field(description="本轮结束后仍未核实的疑似图数")
    library_size: int
    threshold: float
    already_completed: bool = Field(
        default=False, description="续核时该复核号此前已结束，则不做新工作"
    )


class ReviewExclusionCounts(BaseModel):
    digest: int
    readback: int


class ReviewDetail(BaseModel):
    review_token: str
    image_no: str
    status: str
    duplicate_image_no: str | None = None
    result_image_id: int | None = None
    round_count: int
    total_readbacks: int
    exclusions: ReviewExclusionCounts
    suspects_remaining: int
    created_at: str
    updated_at: str
    rounds: list[dict[str, Any]]


class LibrarySummary(BaseModel):
    distance_threshold: float
    digest_algorithm: str | None
    digest_bytes: int
    vector_dimensions: int
    image_count: int
    pending_reviews: int


# --------------------------------------------------------------------------- #
# Application wiring
# --------------------------------------------------------------------------- #


def _database_path(app: FastAPI) -> str:
    return app.state.database_path


def get_connection(request: Request):
    """Yield a fresh SQLite connection per request."""
    yield from _connection_iterator(_database_path(request.app))


def _connection_iterator(path: str):
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def create_app(
    database_path: str | None = None,
    threshold: float | None = None,
) -> FastAPI:
    db_path = database_path or os.environ.get("DEDUP_DB_PATH", "./data/dedup.db")
    env_threshold = os.environ.get("DEDUP_THRESHOLD")
    if threshold is None and env_threshold is not None:
        threshold = float(env_threshold)
    if threshold is None:
        threshold = DEFAULT_THRESHOLD

    maintenance = threshold  # used only if the file is brand new

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        effective = init_database(db_path, maintenance)
        app.state.database_path = db_path
        app.state.threshold = effective
        yield

    app = FastAPI(
        title="商品图查重 API",
        version="1.0.0",
        description=(
            "入库前对商品图做近重复检测。\n\n"
            "* 建库时固定欧氏距离阈值，此后不再改变。\n"
            "* 每张图以 **16 字节** 摘要预筛，只有摘要无法排除的图才回读原向量。\n"
            "* 每轮报告 *实际回读条数*；额度用尽而仍有疑似图时返回复核号，暂缓入库。\n"
            "* 凭复核号与新的回读额度继续；已排除的原向量不会重读，期间新入库的图也会被检查。\n"
            "* 并发提交的近重复图最多收录一张；复核状态持久化，重启后可继续。\n"
        ),
        lifespan=lifespan,
    )

    @app.get("/health", tags=["运维"])
    def health(conn = Depends(get_connection)) -> dict[str, Any]:
        meta = get_meta(conn)
        return {"status": "ok", "meta": meta}

    @app.get("/library", response_model=LibrarySummary, tags=["查询"])
    def library(conn = Depends(get_connection)) -> LibrarySummary:
        return LibrarySummary(**service.library_summary(conn))

    @app.post(
        "/submissions",
        response_model=RoundReport,
        status_code=status.HTTP_201_CREATED,
        tags=["入库"],
        summary="提交图号与特征向量，执行一轮查重",
        responses={
            200: {"description": "重复、暂缓或已存在，未新增图片"},
            409: {"description": "图号已存在（含仍在复核中的同号提交）"},
        },
    )
    def submit(
        payload: SubmitRequest,
        response: Response,
        conn=Depends(get_connection),
    ) -> RoundReport:
        effective = get_threshold(conn)
        try:
            result = service.submit(
                conn,
                payload.image_no,
                payload.vector,
                payload.max_readbacks,
                effective,
            )
        except service.ImageNumberExists as exc:
            detail: dict[str, Any] = {"image_no": exc.image_no}
            if exc.review_token is not None:
                detail["review_token"] = exc.review_token
                detail["hint"] = "resume this review instead of submitting again"
            raise HTTPException(status_code=409, detail=detail)
        if result.outcome != service.OUTCOME_STORED:
            response.status_code = status.HTTP_200_OK
        return RoundReport(**result.__dict__)

    @app.post(
        "/reviews/{token}/continue",
        response_model=RoundReport,
        tags=["入库"],
        summary="凭复核号和新的回读额度继续核实",
        responses={404: {"description": "复核号不存在"}},
    )
    def continue_review(
        token: str,
        payload: ContinueRequest,
        conn = Depends(get_connection),
    ) -> RoundReport:
        effective = get_threshold(conn)
        try:
            result = service.continue_review(
                conn, token, payload.max_readbacks, effective
            )
        except service.ReviewNotFound:
            raise HTTPException(status_code=404, detail="review token not found")
        return RoundReport(**result.__dict__)

    @app.get(
        "/reviews/{token}",
        response_model=ReviewDetail,
        tags=["查询"],
        summary="查看复核进度与每轮实际回读记录",
        responses={404: {"description": "复核号不存在"}},
    )
    def review(token: str, conn = Depends(get_connection)) -> ReviewDetail:
        detail = service.get_review(conn, token)
        if detail is None:
            raise HTTPException(status_code=404, detail="review token not found")
        return ReviewDetail(**detail)

    return app


app = create_app()
