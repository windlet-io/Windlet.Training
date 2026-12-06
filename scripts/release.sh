#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(<VERSION)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "VERSION is not X.Y.Z: $version" >&2; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "working tree not clean" >&2; exit 1; }
if [[ $(git remote get-url origin) != http* ]]; then
    agent=0
    ssh-add -l >/dev/null 2>&1 || agent=$?
    if [ "$agent" -eq 2 ]; then
        eval "$(ssh-agent -s)" >/dev/null
        trap 'ssh-agent -k >/dev/null' EXIT
    fi
    [ "$agent" -eq 0 ] || ssh-add
fi
released=$(git ls-remote --tags origin "refs/tags/v$version") || { echo "could not ask origin whether v$version is released" >&2; exit 1; }
[ -z "$released" ] || { echo "v$version already released; bump VERSION" >&2; exit 1; }
images=registry.windlet.io/playground
docker buildx build --push -t "$images/gpt:$version" -t "$images/gpt:latest" .
docker buildx build --push -f serve/Dockerfile -t "$images/gpt-serve:$version" -t "$images/gpt-serve:latest" .
docker buildx build --push -f planted_bugs/Dockerfile -t "$images/planted-bugs:$version" -t "$images/planted-bugs:latest" .
docker buildx build --push -f fine_tune/Dockerfile --target train -t "$images/fine-tune:$version" -t "$images/fine-tune:latest" .
docker buildx build --push -f fine_tune/Dockerfile --target serve -t "$images/adapter-serve:$version" -t "$images/adapter-serve:latest" .
docker buildx build --push -f score/Dockerfile -t "$images/score:$version" -t "$images/score:latest" .
docker buildx build --push -f fine_tune/Dockerfile --target score -t "$images/adapter-score:$version" -t "$images/adapter-score:latest" .
git tag "v$version" 2>/dev/null || [ "$(git rev-parse "v$version^{}")" = "$(git rev-parse HEAD)" ] || { echo "local tag v$version is on another commit" >&2; exit 1; }
pushed=
for attempt in 1 2 3; do
    if git push origin HEAD "v$version"; then
        pushed=yes
        break
    fi
    sleep 10
done
[ -n "$pushed" ] || { echo "images are pushed but the git push failed; run: git push origin HEAD v$version" >&2; exit 1; }
for name in gpt gpt-serve planted-bugs fine-tune adapter-serve score adapter-score; do
    echo "$images/$name:$version"
done
