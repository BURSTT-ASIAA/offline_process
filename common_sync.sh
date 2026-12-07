#!/bin/bash
# common_sync.sh: keep data that several nodes need (now: the zcu216 first-stage BFM logs, written on burstt15
# only) in a shared pool, and copied back into the same original path on every node.
#   push: this node's files -> $POOL/<name>/          (new or newer files only; nothing is deleted)
#   pull: $POOL/<name>/ -> this node's original path  (so every tool finds them where the producer keeps them)
# Run on every node from cron as the owner of the local folders (ubuntu), from a LOCAL copy (not from a home
# folder on /burstt_data2: that would fail exactly when the pool is down), e.g.
#   cp common_sync.sh /data/burstt-log/;  crontab: */10 * * * * /data/burstt-log/common_sync.sh >/dev/null 2>&1
#   common_sync.sh [--push-only | --pull-only] [-v]
# If the pool is not mounted or does not answer, it logs that and exits: the local copies stay as they are, so
# everything keeps working with the data of the last sync (only newer logs from other nodes are missing).
POOL=${POOL:-/burstt_data2/burstt-common}
LOG=${LOG:-/tmp/common_sync_$(id -un).log}
ITEMS=(
   "bfm1|/data/burstt-log/bfm1|bfm-*.npz"           # zcu216_writeBFM_log.py logs (FUS and outriggers)
   # "aconf|/home/ubuntu/rfsoc/python_zcu216|*.config"
)
PUSH=1; PULL=1; V=""
for a in "$@"; do
   case $a in --push-only) PULL=0;; --pull-only) PUSH=0;; -v) V=-v;; esac
done
log() { echo "$(date '+%F %T') $(hostname -s): $*" >> "$LOG"; [ -n "$V" ] && echo "$*"; }
exec 9>/tmp/common_sync_$(id -un).lock
flock -n 9 || { log "previous run still busy: skip"; exit 0; }
# the pool: mounted, answering (an NFS mount can hang: bounded by timeout) and writable
if ! timeout 10 mountpoint -q "${POOL%/*}" || ! timeout 10 mkdir -p "$POOL"; then
   log "pool $POOL not available: local copies left as they are"
   exit 0
fi
for it in "${ITEMS[@]}"; do
   IFS='|' read -r name dir pat <<< "$it"
   name=${name// /}
   [ -n "$name" ] || continue
   timeout 10 mkdir -p "$POOL/$name" || { log "$POOL/$name: cannot create"; continue; }
   if [ $PUSH = 1 ] && [ -d "$dir" ] && compgen -G "$dir/$pat" > /dev/null; then
      n=$(timeout 3600 rsync -rt --update --itemize-changes --chmod=Dugo=rwx,Fugo=rw --include="$pat" --exclude='*' "$dir/" "$POOL/$name/" | grep -c '^>f')
      [ $? -le 1 ] && log "push $name: $n files" || log "push $name: rsync failed"
   fi
   if [ $PULL = 1 ]; then
      mkdir -p "$dir" 2>/dev/null
      if [ -w "$dir" ]; then
         n=$(timeout 3600 rsync -rt --update --itemize-changes --include="$pat" --exclude='*' "$POOL/$name/" "$dir/" | grep -c '^>f')
         log "pull $name: $n files"
      else
         log "pull $name: $dir not writable by $(id -un)"
      fi
   fi
done
