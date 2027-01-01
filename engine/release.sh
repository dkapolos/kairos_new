#!/usr/bin/env bash
# Release the engine to Cloud Run in separate, reviewable steps. Run by the service's owner, for example in Cloud Shell.
#
#   bash engine/release.sh candidate   build and test the image, deploy it WITHOUT traffic, ask the acceptance questions
#   bash engine/release.sh promote     only after a passing candidate: same image without the test allowlist, then traffic
#   bash engine/release.sh rollback    give traffic back to the revision that served before
#   bash engine/release.sh status      which revision serves now
#
# It changes no secret, bucket, scheduler or queue, and starts no news or Twin refresh. The API key is read from
# Secret Manager into the environment of one process; it is not printed or written. State and evidence: ~/kairos-release.
set -euo pipefail

PROJECT=kairos-api-aa6ab8
SERVICE=kairos-api
REPO=europe-west1-docker.pkg.dev/$PROJECT/cloud-run-source-deploy/$SERVICE
R=(--region europe-west1 --project "$PROJECT")
ENGINE=$(cd "$(dirname "$0")" && pwd)
OUT=${KAIROS_RELEASE_DIR:-$HOME/kairos-release}

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

# The commit is what the image will claim to be, so it is read from git, or from the file a source archive carries.
if [ -f "$ENGINE/../SOURCE_COMMIT" ]; then
  COMMIT=$(tr -d '[:space:]' < "$ENGINE/../SOURCE_COMMIT")
else
  COMMIT=$(git -C "$ENGINE" rev-parse HEAD)
  [ -z "$(git -C "$ENGINE" status --porcelain -- .)" ] || die "engine/ has uncommitted changes; the image would not match its commit"
fi
[[ $COMMIT =~ ^[0-9a-f]{40}$ ]] || die "no valid commit for this source"
TAG=cov-${COMMIT:0:7}
STATE=$OUT/$TAG
mkdir -p "$STATE"

service() { gcloud run services describe "$SERVICE" "${R[@]}" --format=json; }
serving() { service | jq -r '[.status.traffic[] | select(.percent==100) | .revisionName][0] // empty'; }
created() { service | jq -r '.status.latestCreatedRevisionName'; }
host()    { service | jq -r '.status.url' | sed 's#^https://##'; }
digest()  { gcloud artifacts docker images describe "$REPO:$TAG" --project "$PROJECT" --format='value(image_summary.digest)' 2>/dev/null; }

accept() { # URL, folder, revision
  KAIROS_API_KEY=$(gcloud secrets versions access latest --secret=kairos-api-key --project "$PROJECT") \
    python3 "$ENGINE/tests/accept_answers.py" "$1" --out "$2" --revision "$3" --commit "$COMMIT"
}
passed() { # folder, revision. The questions of this commit, each of them once and no other, and every check of each one passed
  local want; want=$(python3 "$ENGINE/tests/accept_answers.py" --list) || return 1
  [ -f "$1/manifest.json" ] && jq -e --arg r "$2" --arg c "$COMMIT" --argjson want "$want" \
    '.all_passed and .expected_revision==$r and .expected_commit==$c and ($want|length)>0 and ([.runs[].id]|sort)==($want|sort)
     and all(.runs[]; (.checks|length)>0 and all(.checks[]; .passed))' "$1/manifest.json" >/dev/null
}
fresh() { local d="$1" n=1; while [ -e "$d-$n" ]; do n=$((n + 1)); done; echo "$d-$n"; }

candidate() {
  local before image h url cand dir
  before=$(serving); [ -n "$before" ] || die "no single revision has 100% of the traffic; settle that first"
  [ -f "$STATE/previous" ] || echo "$before" > "$STATE/previous"
  say "Serving now, and the rollback target: $(cat "$STATE/previous")"

  if [ -z "$(digest)" ]; then
    say "Build and full test suite in the image as uid 10001 (about 20 minutes)"
    gcloud builds submit "$ENGINE" --config "$ENGINE/cloudbuild.yaml" "${R[@]}" --substitutions "_TAG=$TAG,_COMMIT=$COMMIT"
  else
    say "Image $TAG exists; it is only pushed after its tests pass, so the build is not repeated"
  fi
  image=$REPO@$(digest); echo "$image" > "$STATE/image"

  h=$(host); url=https://$TAG---$h
  say "Candidate without traffic: $image"
  gcloud run deploy "$SERVICE" --image "$image" "${R[@]}" --no-traffic --tag "$TAG" \
    --update-env-vars "KAIROS_ALLOWED_SERVICE_URLS=$url"
  cand=$(created); echo "$cand" > "$STATE/candidate"
  [ "$(serving)" = "$before" ] || die "the serving revision changed while deploying the candidate"

  dir=$(fresh "$STATE/acceptance-candidate")
  say "Acceptance questions on $cand (evidence in $dir)"
  accept "$url" "$dir" "$cand" && passed "$dir" "$cand" || die "acceptance failed or is not complete; production is unchanged. Send $dir/manifest.json"
  echo "$dir" > "$STATE/accepted"
  say "Candidate passed. Production is unchanged. Next: bash engine/release.sh promote"
}

promote() {
  local dir cand new now dir2
  [ -f "$STATE/accepted" ] || die "no passing candidate for $COMMIT; run 'candidate' first"
  dir=$(cat "$STATE/accepted"); cand=$(cat "$STATE/candidate")
  passed "$dir" "$cand" || die "the acceptance record of $cand is missing or did not pass"
  now=$(serving); [ "$now" = "$(cat "$STATE/previous")" ] || die "traffic moved since the candidate was made (now $now); run 'candidate' again after checking"

  say "Same image, without the test allowlist"
  gcloud run deploy "$SERVICE" --image "$(cat "$STATE/image")" "${R[@]}" --no-traffic --tag "$TAG-release" \
    --remove-env-vars KAIROS_ALLOWED_SERVICE_URLS
  new=$(created); echo "$new" > "$STATE/release"
  gcloud run revisions describe "$new" "${R[@]}" --format=json | jq -e \
    '[.spec.containers[].env[]? | select(.name=="KAIROS_ALLOWED_SERVICE_URLS")] | length == 0' >/dev/null \
    || die "$new still carries KAIROS_ALLOWED_SERVICE_URLS"

  printf '\nMove all production traffic from %s to %s? Type the word promote: ' "$now" "$new"
  read -r answer; [ "$answer" = promote ] || die "not confirmed; production is unchanged"
  gcloud run services update-traffic "$SERVICE" "${R[@]}" --to-revisions "$new=100"
  [ "$(serving)" = "$new" ] || die "traffic does not show $new at 100%"

  dir2=$(fresh "$STATE/acceptance-production")
  say "The same questions on the serving revision (evidence in $dir2)"
  accept "https://$(host)" "$dir2" "$new" && passed "$dir2" "$new" || die "$new serves but a check failed. To go back: bash engine/release.sh rollback"
  say "Serving: $new, commit $COMMIT. Rollback target: $(cat "$STATE/previous")"
}

rollback() {
  [ -f "$STATE/previous" ] || die "no earlier revision recorded in $STATE"
  gcloud run services update-traffic "$SERVICE" "${R[@]}" --to-revisions "$(cat "$STATE/previous")=100"
  say "Serving: $(serving)"
}

case "${1:-}" in
  candidate) candidate ;;
  promote) promote ;;
  rollback) rollback ;;
  status) echo "commit $COMMIT, serving $(serving)" ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
