#!/bin/zsh
# Keep MAXJOBS (default 1) dear jobs running from queue.txt; save each finished job's log and delete the job.
# A job that ends without @@ITEM lines is retried once at the end of the queue.
cd ${1:-${0:a:h}}  # the work dir with specs/, logs/ and queue.txt
touch done.txt retried.txt
while true; do
  oc get jobs -n llm-d-pic -l batch=dear -o jsonpath='{range .items[*]}{.metadata.name} {.status.succeeded} {.status.failed}{"\n"}{end}' </dev/null > st.txt 2>/dev/null || { sleep 60; continue; }
  while read -r j ok bad; do
    [ -z "$j" ] && continue
    if [ "$ok" = 1 ] || [ "$bad" = 1 ]; then
      oc logs -n llm-d-pic job/$j </dev/null 2>&1 | grep -v PATCH | sed -E "s/[A-Za-z0-9+/=_]{200,}/<long>/g" > logs/$j.log
      [ $(wc -l < logs/$j.log) -lt 100 ] && ! grep -q '^@@' logs/$j.log && { echo "FETCHRETRY $j"; continue; }
      oc delete job -n llm-d-pic $j --cascade=background --wait=false </dev/null >/dev/null
      if grep -q "^@@ITEM" logs/$j.log; then echo "$(date +%H:%M) saved $j"; echo $j >> done.txt
      else cp logs/$j.log logs/$j.failed; echo "$(date +%H:%M) NOITEMS $j"
        grep -qx $j retried.txt || { echo $j >> retried.txt; echo $j >> queue.txt; }
      fi
    fi
  done < st.txt
  active=$(grep -c . st.txt); active=$((active - $(awk '$2==1||$3==1' st.txt | wc -l)))
  while [ $active -lt ${MAXJOBS:-1} ] && [ -s queue.txt ]; do
    j=$(head -1 queue.txt); sed -i '' 1d queue.txt
    oc create -f specs/$j.json </dev/null >/dev/null && { echo "$(date +%H:%M) launched $j"; active=$((active + 1)); }
  done
  [ ! -s queue.txt ] && [ $active -eq 0 ] && { echo ALLDONE; exit 0; }
  sleep 120
done
