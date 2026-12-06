#!/usr/bin/env bash
# Download SmartDoc 2015 Challenge 1 (v2.0.0) and our MIDV-500 subset into
# $DOCLOC_DATA/raw (default ~/CS423/data/raw).
#
#   scripts/download_data.sh             # both datasets
#   scripts/download_data.sh smartdoc    # only SmartDoc
#   scripts/download_data.sh midv500     # only MIDV-500
#
# SmartDoc is checked against the release's sha256.chksum and extracted to
# raw/smartdoc. MIDV-500 has no checksum file, so each zip is tested with
# `unzip -t` before it is accepted. Accepted zips get a "<name>.zip OK" line in
# raw/indirme.log; scripts/prepare_midv500.py only processes those.
# Finished steps are skipped when the script is run again.
set -euo pipefail

ROOT="${DOCLOC_DATA:-$HOME/CS423/data}"
RAW="$ROOT/raw"
LOG="$RAW/indirme.log"

SMARTDOC_URL="${SMARTDOC_URL:-https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0}"
MIDV_URL="${MIDV_URL:-ftp://smartengines.com/midv-500/dataset}"
MIDV_TYPES=(
    01_alb_id
    06_bra_passport
    11_cze_passport
    16_deu_passport_new
    21_esp_id_old
    26_hrv_drvlic
    31_jpn_drvlic
    36_pol_drvlic
    41_srb_passport
    46_ury_passport
)

log() {
    echo "[$(date +%T)] $*" | tee -a "$LOG"
}

sha256_check() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c -
    else
        shasum -a 256 -c -
    fi
}

download_smartdoc() {
    if [ -f "$RAW/SMARTDOC_DONE" ]; then
        echo "SmartDoc: already done"
        return
    fi
    log "SmartDoc: downloading frames.tar.gz"
    curl -fL --retry 3 -o "$RAW/frames.tar.gz" "$SMARTDOC_URL/frames.tar.gz"
    curl -fsSL --retry 3 -o "$RAW/sha256.chksum" "$SMARTDOC_URL/sha256.chksum"

    # The checksum file also lists models.tar.gz, which we do not need.
    if ! (cd "$RAW" && grep ' frames.tar.gz$' sha256.chksum | sha256_check); then
        rm -f "$RAW/frames.tar.gz"
        log "SmartDoc: checksum mismatch, archive removed"
        exit 1
    fi

    mkdir -p "$RAW/smartdoc"
    tar -xzf "$RAW/frames.tar.gz" -C "$RAW/smartdoc"
    rm "$RAW/frames.tar.gz"
    touch "$RAW/SMARTDOC_DONE"
    log "SmartDoc OK"
}

download_midv500() {
    mkdir -p "$RAW/midv500_zips"
    local name zip part
    for name in "${MIDV_TYPES[@]}"; do
        zip="$RAW/midv500_zips/$name.zip"
        part="$zip.part"
        if [ -f "$ROOT/midv500/$name/index.csv" ] || grep -q "$name.zip OK\$" "$LOG" 2>/dev/null; then
            echo "$name: already done"
            continue
        fi
        # Download under a temporary name so an interrupted transfer never
        # looks like a finished zip.
        curl -fsS --retry 3 -o "$part" "$MIDV_URL/$name.zip"
        if ! unzip -tq "$part" >/dev/null; then
            rm -f "$part"
            log "$name.zip: corrupt download, removed"
            exit 1
        fi
        mv "$part" "$zip"
        log "$name.zip OK"
    done
    touch "$RAW/MIDV_DONE"
}

main() {
    mkdir -p "$RAW"
    local targets=("$@")
    if [ ${#targets[@]} -eq 0 ]; then
        targets=(smartdoc midv500)
    fi
    local t
    for t in "${targets[@]}"; do
        case "$t" in
            smartdoc) download_smartdoc ;;
            midv500) download_midv500 ;;
            *) echo "unknown dataset: $t (use smartdoc or midv500)" >&2; exit 2 ;;
        esac
    done
}

main "$@"
