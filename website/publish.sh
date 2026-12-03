#!/bin/bash
# Publish the website to the public GitHub Pages repo addisonwu05/constructionbench-site.
#
#   bash website/publish.sh
#
# It takes the site from the private repo on GitHub (origin/main, folder website/), not from this Desktop folder,
# so iCloud never has to download anything. It copies only what the page needs (no build scripts), scans the copy
# for keys and local paths, and commits and pushes only from inside its own folder ~/constructionbench-site.
set -euo pipefail

REPO_PRIVATE=https://github.com/addisonwu05/ConstructionCollabBench.git
PUBLIC=addisonwu05/constructionbench-site
SRC=$HOME/.cb-site-src          # sparse clone of the private repo, website/ only
DST=$HOME/constructionbench-site

# 1. the site as it is on GitHub
if [ -d "$SRC/.git" ]; then
  git -C "$SRC" fetch -q --depth 1 origin main && git -C "$SRC" reset -q --hard origin/main
else
  rm -rf "$SRC"
  git clone -q --depth 1 --filter=blob:none --sparse "$REPO_PRIVATE" "$SRC"
  git -C "$SRC" sparse-checkout set website
fi
echo "source: $(git -C "$SRC" log --oneline -1)"

# 2. copy what the page needs
mkdir -p "$DST"
rsync -a --delete \
  --exclude '.git' --exclude '__pycache__' --exclude '.git_copies' --exclude '.gitignore' \
  --exclude 'build_data.py' --exclude 'build_media.py' --exclude 'serve.py' --exclude 'publish.sh' \
  "$SRC/website/" "$DST/"
touch "$DST/.nojekyll"
cd "$DST"
[ "$(pwd -P)" = "$(cd "$DST" && pwd -P)" ] || { echo "not in $DST, stopping"; exit 1; }
echo "copy: $(find . -type f -not -path './.git/*' | wc -l | tr -d ' ') files, $(du -sh --exclude=.git . 2>/dev/null | cut -f1 || du -sh . | cut -f1)"

# 3. nothing secret or local goes out
if grep -rlE 'AKIA[0-9A-Z]{16}|sk-ant-[A-Za-z0-9_-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|ghp_[A-Za-z0-9]{30,}|/Users/addisonwu|aw2418@' \
     --include='*.js' --include='*.html' --include='*.css' --include='*.json' --exclude-dir=.git . ; then
  echo "scan found the files above, stopping"; exit 1
fi
echo "scan: clean"

# 4. commit and push, only from this folder's own repo
if [ ! -d .git ]; then
  git init -q -b main
fi
[ "$(git rev-parse --show-toplevel)" = "$(pwd -P)" ] || { echo "git root is not $DST, stopping"; exit 1; }
git add -A
git commit -q -m "Update site from ConstructionCollabBench $(git -C "$SRC" rev-parse --short HEAD)" || echo "nothing new to commit"
if ! gh repo view "$PUBLIC" >/dev/null 2>&1; then
  gh repo create "$PUBLIC" --public --description "ConstructionBench: How does collaborative visual construction scale?"
fi
git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$PUBLIC.git"
git push -q -u origin main
echo "pushed to https://github.com/$PUBLIC"

# 5. GitHub Pages from the main branch
gh api "repos/$PUBLIC/pages" >/dev/null 2>&1 || gh api -X POST "repos/$PUBLIC/pages" -f "source[branch]=main" -f "source[path]=/" >/dev/null
for i in $(seq 1 60); do
  s=$(gh api "repos/$PUBLIC/pages/builds/latest" --jq '.status' 2>/dev/null || echo pending)
  [ "$s" = "built" ] || [ "$s" = "errored" ] && break
  sleep 10
done
echo "pages build: $s"
curl -s -o /dev/null -w "https://addisonwu05.github.io/constructionbench-site/ -> %{http_code}\n" "https://addisonwu05.github.io/constructionbench-site/"
