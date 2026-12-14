#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p models
if [ -e .env ]; then
    echo 'Keeping existing .env (see .env.example for required settings).'
    exit 0
fi
umask 077
key=$(openssl rand -hex 32)
test "${#key}" -eq 64
set -C
sed -e "s/^VRMA_TO_TEXT_API_KEY=.*/VRMA_TO_TEXT_API_KEY=$key/" \
    -e "s/^VRMA_UID=.*/VRMA_UID=$(id -u)/" \
    -e "s/^VRMA_GID=.*/VRMA_GID=$(id -g)/" .env.example > .env
echo 'Created .env with a new API key.'
