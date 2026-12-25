#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SDK_API="${OHOS_SDK_API:-23}"
BUILD_MODE="debug"
APP_FEATURE="hos_system_app"
DEVICE_UDID=""
OHOS_SDK_BASE="${OHOS_BASE_SDK_HOME:-}"
HAPSIGNER_DIST="${OHOS_HAPSIGNER_DIST:-}"
BUILD_ONLY=0
SIGN_ONLY_HAP=""
OUTPUT_HAP=""

usage() {
    cat <<USAGE
Usage: $(basename "$0") [options]

Modes:
  Default                 Build unsigned HAP with hvigorw and debug-sign for --udid
  --build-only            Build unsigned HAP only (no UDID / signing tool required)
  --sign-only <HAP>       Sign an existing unsigned HAP (e.g. from GitHub Releases)

Options:
  --udid <UDID>            Target device UDID from "hdc shell bm get -u" (required when signing)
  --sdk-api <API>          OpenHarmony SDK API level (default: 23; set 24+ for OHOS 7.0+)
  --sdk-base <DIR>         OpenHarmony SDK linux base directory containing <API>/
  --hapsigner-dist <DIR>   Directory containing OpenHarmony.p12, PEM certs, and profile templates
  --app-feature <FEATURE>  hos_system_app (default, required on Linux 6.6 RS) or hos_normal_app
  --build-mode <MODE>      debug (default) or release
  --out <HAP>              Output path for signed HAP (default: entry/.../entry-default-signed.hap)
  -h, --help               Show this help message
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --udid) DEVICE_UDID="$2"; shift 2 ;;
        --sdk-api) SDK_API="$2"; shift 2 ;;
        --sdk-base) OHOS_SDK_BASE="$2"; shift 2 ;;
        --hapsigner-dist) HAPSIGNER_DIST="$2"; shift 2 ;;
        --app-feature) APP_FEATURE="$2"; shift 2 ;;
        --build-mode) BUILD_MODE="$2"; shift 2 ;;
        --build-only) BUILD_ONLY=1; shift ;;
        --sign-only) SIGN_ONLY_HAP="$2"; shift 2 ;;
        --out) OUTPUT_HAP="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ "${BUILD_ONLY}" -eq 1 && -n "${SIGN_ONLY_HAP}" ]]; then
    echo "[ERROR] --build-only and --sign-only cannot be used together" >&2
    exit 2
fi

if [[ -z "${OHOS_SDK_BASE}" ]]; then
    echo "[ERROR] Set OHOS_BASE_SDK_HOME or pass --sdk-base <dir>" >&2
    exit 2
fi

if [[ ! -d "${OHOS_SDK_BASE}/${SDK_API}" ]]; then
    echo "[ERROR] OpenHarmony SDK API ${SDK_API} not found under ${OHOS_SDK_BASE}" >&2
    exit 2
fi

if [[ "${BUILD_ONLY}" -eq 0 && -z "${DEVICE_UDID}" ]]; then
    echo "[ERROR] Pass --udid <UDID> (obtain via: hdc shell bm get -u)" >&2
    exit 2
fi

cd "${PROJECT_DIR}"

if [[ -n "${SIGN_ONLY_HAP}" ]]; then
    UNSIGNED_HAP="${SIGN_ONLY_HAP}"
    SIGNED_HAP="${OUTPUT_HAP:-${SIGN_ONLY_HAP%.hap}-signed.hap}"
else
    printf "sdk.dir=%s\n" "${OHOS_SDK_BASE}" > local.properties
    ohpm install --all
    (cd entry && ohpm install --all)
    hvigorw assembleHap --mode module -p product=default -p buildMode="${BUILD_MODE}" --no-daemon
    UNSIGNED_HAP="${PROJECT_DIR}/entry/build/default/outputs/default/entry-default-unsigned.hap"
    SIGNED_HAP="${OUTPUT_HAP:-${PROJECT_DIR}/entry/build/default/outputs/default/entry-default-signed.hap}"
fi

if [[ ! -f "${UNSIGNED_HAP}" ]]; then
    echo "[ERROR] Unsigned HAP not found: ${UNSIGNED_HAP}" >&2
    exit 1
fi

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
    echo "[OK] Unsigned HAP ready: ${UNSIGNED_HAP}"
    exit 0
fi

SIGN_TOOL="${OHOS_SDK_BASE}/${SDK_API}/toolchains/lib/hap-sign-tool.jar"
if [[ -z "${HAPSIGNER_DIST}" ]]; then
    HAPSIGNER_DIST="${OHOS_SDK_BASE}/${SDK_API}/toolchains/lib"
fi
KEYSTORE="${HAPSIGNER_DIST}/OpenHarmony.p12"
PROFILE_CERT="${HAPSIGNER_DIST}/OpenHarmonyProfileDebug.pem"
APP_CERT="${HAPSIGNER_DIST}/OpenHarmonyApplication.pem"
PROFILE_TPL="${HAPSIGNER_DIST}/UnsgnedDebugProfileTemplate.json"

for req in "${UNSIGNED_HAP}" "${SIGN_TOOL}" "${KEYSTORE}" "${PROFILE_CERT}" "${APP_CERT}" "${PROFILE_TPL}"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] Missing required signing file: ${req}" >&2
        exit 1
    fi
done

SIGN_TMP="$(mktemp -d)"
trap 'rm -rf "${SIGN_TMP}"' EXIT

python3 - "${PROFILE_TPL}" "${SIGN_TMP}/profile.json" "${DEVICE_UDID}" "${APP_FEATURE}" << "PY"
import json, sys, time
tpl = json.load(open(sys.argv[1]))
tpl["validity"]["not-before"] = int(time.time()) - 86400
tpl["validity"]["not-after"] = int(time.time()) + 86400 * 365 * 5
tpl["bundle-info"]["bundle-name"] = "com.opi5p.rknnyolo"
tpl["bundle-info"]["app-feature"] = sys.argv[4]
tpl["debug-info"]["device-ids"] = [sys.argv[3]]
json.dump(tpl, open(sys.argv[2], "w"), indent=4)
PY

java -jar "${SIGN_TOOL}" sign-profile \
    -keyAlias "openharmony application profile debug" \
    -signAlg "SHA256withECDSA" \
    -mode "localSign" \
    -profileCertFile "${PROFILE_CERT}" \
    -inFile "${SIGN_TMP}/profile.json" \
    -keystoreFile "${KEYSTORE}" \
    -outFile "${SIGN_TMP}/profile.p7b" \
    -keyPwd "123456" \
    -keystorePwd "123456"

java -jar "${SIGN_TOOL}" sign-app \
    -keyAlias "openharmony application release" \
    -signAlg "SHA256withECDSA" \
    -mode "localSign" \
    -appCertFile "${APP_CERT}" \
    -profileFile "${SIGN_TMP}/profile.p7b" \
    -inFile "${UNSIGNED_HAP}" \
    -keystoreFile "${KEYSTORE}" \
    -outFile "${SIGNED_HAP}" \
    -keyPwd "123456" \
    -keystorePwd "123456" \
    -compatibleVersion "${SDK_API}" \
    -signCode 1

echo "[OK] Signed HAP ready: ${SIGNED_HAP}"
