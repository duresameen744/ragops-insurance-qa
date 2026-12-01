#!/usr/bin/env bash
set -e
curl -X PUT http://localhost:6333/collections/policies \
  -H 'Content-Type: application/json' \
  -d '{"vectors":{"size":384,"distance":"Cosine"},"shard_number":3,"replication_factor":2}'
echo