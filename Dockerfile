FROM rust:1.100-alpine@sha256:1906bb6dd3d6de828a5b0707f06fb35c1f1de4e79c3bceb0193df54e7caa6d32 AS build

WORKDIR /build

RUN apk add --no-cache musl-dev

COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --locked

FROM alpine:3.23@sha256:469c9ea410b9215eaee7976ba6c0639039b444be8e5d638f7abbada189971eb2 AS models

RUN apk add --no-cache curl

COPY scripts/download-models.sh /download-models.sh

RUN sh /download-models.sh /models

FROM scratch

COPY --from=build /build/target/release/toki-pona /app/toki-pona
COPY --from=models /models /app/models

WORKDIR /app

USER 65534:65534

EXPOSE 8080

ENTRYPOINT ["/app/toki-pona"]