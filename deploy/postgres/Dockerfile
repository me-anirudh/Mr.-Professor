# PostgreSQL 17 + pgvector 0.8.7 (official image) + pg_textsearch 1.5.1 (true BM25).
# Built from the pinned, checksum-verified source tarball; no network access at runtime.
ARG PG_MAJOR=17
ARG PGVECTOR_TAG=0.8.7-pg17-bookworm

FROM pgvector/pgvector:${PGVECTOR_TAG} AS build
ARG PG_MAJOR
ARG PG_TEXTSEARCH_VERSION=1.5.1
ARG PG_TEXTSEARCH_SHA256=5b90a160c4aa9ab78c72ab41eb761146a601485bff5e271f05a44d3da7493d5b
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
      "postgresql-server-dev-${PG_MAJOR}" \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN curl -fsSL -o pg_textsearch.tar.gz \
      "https://github.com/timescale/pg_textsearch/releases/download/v${PG_TEXTSEARCH_VERSION}/pg_textsearch-${PG_TEXTSEARCH_VERSION}.tar.gz" \
 && echo "${PG_TEXTSEARCH_SHA256}  pg_textsearch.tar.gz" | sha256sum -c - \
 && tar -xzf pg_textsearch.tar.gz \
 && cd "pg_textsearch-${PG_TEXTSEARCH_VERSION}" \
 && make && make install DESTDIR=/out

FROM pgvector/pgvector:${PGVECTOR_TAG}
COPY --from=build /out/ /
# Extensions are created by the application's migrations, not here.
