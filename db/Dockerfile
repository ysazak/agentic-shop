# Postgres 17 with pgvector (vector search) and Apache AGE (graph queries).
# Both source images are based on Debian trixie. Keep that in sync when you
# change a tag: age.so is compiled against the C library of its base image.
FROM apache/age:release_PG17_1.7.0 AS age

FROM pgvector/pgvector:1.0.0-pg17-trixie

COPY --from=age /usr/lib/postgresql/17/lib/age.so /usr/lib/postgresql/17/lib/
COPY --from=age /usr/share/postgresql/17/extension/age* /usr/share/postgresql/17/extension/

CMD ["postgres", "-c", "shared_preload_libraries=age"]
