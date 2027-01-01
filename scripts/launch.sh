#!/usr/bin/env bash
# Variant selection for ./start.sh.
# Sourced, never executed. The original Nano TP=1 invocation does not call
# nc_resolve_launch, so this file must not change the environment on source.
#
# A variant is selected only by an explicit extra argument or by one of
# MODEL, QUANT, FITQ=1, DERISKED=1, NANO_TP2=1 already exported in the
# environment. TP and NC_LOCAL_P2P alone leave ./start.sh on the original path.
# scripts/local.sh is not consulted here; the selected implementation loads it.

nc_is_original_invocation() {
  [[ -n "${MODEL:-}" || -n "${QUANT:-}" ]] && return 1
  [[ "${FITQ:-0}" == "1" || "${DERISKED:-0}" == "1" || "${NANO_TP2:-0}" == "1" ]] && return 1
  local argc=$#
  if (( argc == 0 )); then
    return 0
  fi
  if (( argc == 1 )); then
    case "$1" in
      restart|status|banner|-h|--help|help) return 0 ;;
    esac
  fi
  return 1
}

nc_normalize_quant() {
  local raw="${1:-}"
  local lower
  lower="$(printf '%s' "${raw}" | tr '[:upper:]' '[:lower:]')"
  case "${lower}" in
    "" ) printf '' ;;
    lossless|mxfp8|mxfp4|fp4|default) printf 'lossless' ;;
    fitq|fitq2|3.5bpw|fitq2-3.5bpw) printf 'fitq' ;;
    derisked) printf 'derisked' ;;
    derisked-fitq|derisked-fitq2) printf 'derisked-fitq' ;;
    *)
      printf '[start] Unknown quant %q (lossless, fitq, derisked, derisked-fitq)\n' "${raw}" >&2
      return 1
      ;;
  esac
}

# Sets NC_IMPL, NC_ACTION, NC_MODEL, NC_QUANT, NC_TP and exports the
# selectors the chosen implementation already understands.
nc_resolve_launch() {
  local model="${MODEL:-}"
  local quant="${QUANT:-}"
  local tp=""
  local action="start"
  local local_p2p=0
  local explicit_weights=0
  local arg norm

  [[ -n "${MODEL_DIR:-}${HF_REPO_ID:-}" ]] && explicit_weights=1
  if [[ "${NANO_TP2:-0}" == "1" && -z "${model}" ]]; then
    model="nano"
  fi
  if [[ -z "${quant}" && "${FITQ:-0}" == "1" ]]; then
    model="${model:-flash}"
    if [[ "${DERISKED:-0}" == "1" ]]; then
      quant="derisked-fitq"
    else
      quant="fitq"
    fi
  elif [[ -z "${quant}" && "${DERISKED:-0}" == "1" ]]; then
    model="${model:-flash}"
    quant="derisked"
  fi

  while (( $# )); do
    arg="$1"
    case "${arg}" in
      -h|--help|help)
        action="help"
        ;;
      --model)
        [[ $# -ge 2 ]] || { printf '[start] Missing value for --model\n' >&2; return 1; }
        model="$2"
        shift
        ;;
      --model=*)
        model="${arg#--model=}"
        ;;
      --quant)
        [[ $# -ge 2 ]] || { printf '[start] Missing value for --quant\n' >&2; return 1; }
        quant="$2"
        shift
        ;;
      --quant=*)
        quant="${arg#--quant=}"
        ;;
      --tp)
        [[ $# -ge 2 ]] || { printf '[start] Missing value for --tp\n' >&2; return 1; }
        tp="$2"
        shift
        ;;
      --tp=*)
        tp="${arg#--tp=}"
        ;;
      --model-dir)
        [[ $# -ge 2 ]] || { printf '[start] Missing value for --model-dir\n' >&2; return 1; }
        export MODEL_DIR="$2"
        explicit_weights=1
        shift
        ;;
      --model-dir=*)
        export MODEL_DIR="${arg#--model-dir=}"
        explicit_weights=1
        ;;
      --local-p2p)
        local_p2p=1
        ;;
      nano|flash)
        model="${arg}"
        ;;
      lossless|mxfp8|mxfp4|fp4|default|fitq|fitq2|3.5bpw|fitq2-3.5bpw|derisked|derisked-fitq|derisked-fitq2)
        quant="${arg}"
        ;;
      restart|status|banner|download|nfs-setup|nfs)
        action="${arg}"
        ;;
      *)
        printf '[start] Unknown argument %q\n' "${arg}" >&2
        printf '[start] Original Nano commands: ./start.sh [restart|status|banner]\n' >&2
        printf '[start] Variants: ./start.sh nano --tp 2 | ./start.sh flash [--quant fitq|derisked|derisked-fitq] [--tp 2|4]\n' >&2
        return 1
        ;;
    esac
    shift
  done

  if [[ "${action}" == "help" ]]; then
    NC_IMPL="help"
    NC_ACTION="help"
    NC_MODEL=""
    NC_QUANT=""
    NC_TP=""
    return 0
  fi

  [[ "${action}" == "nfs" ]] && action="nfs-setup"
  norm="$(nc_normalize_quant "${quant}")" || return 1
  quant="${norm}"

  model="$(printf '%s' "${model}" | tr '[:upper:]' '[:lower:]')"
  if [[ -z "${model}" ]]; then
    if [[ -n "${quant}" ]]; then
      model="flash"
    else
      model="nano"
    fi
  fi
  case "${model}" in
    nano|flash) ;;
    *)
      printf '[start] Unknown model %q (nano or flash)\n' "${model}" >&2
      return 1
      ;;
  esac

  if [[ "${model}" == "nano" && -n "${quant}" && "${quant}" != "lossless" ]]; then
    printf '[start] Nano is the native MXFP8 checkpoint. %s is a Flash weight set.\n' "${quant}" >&2
    return 1
  fi

  if [[ "${model}" == "flash" && -z "${quant}" ]]; then
    quant="lossless"
  fi
  # NC_LOCAL_P2P stays ignored for a bare ./start.sh. Once a Flash variant is
  # selected, the same variable chooses the single-host path over the Spark cluster.
  if [[ "${NC_LOCAL_P2P:-0}" == "1" && "${model}" == "flash" ]]; then
    local_p2p=1
  fi

  # --tp already won if it was passed. Otherwise an exported TP applies to Flash
  # only; a bare TP= does not reach this function, and `./start.sh nano` stays TP=1.
  if [[ -z "${tp}" ]]; then
    if [[ "${model}" == "flash" && -n "${TP:-}" ]]; then
      tp="${TP}"
    elif [[ "${model}" == "nano" && "${NANO_TP2:-0}" == "1" ]]; then
      tp="2"
    elif [[ "${model}" == "nano" ]]; then
      tp="1"
    elif [[ "${quant}" == "fitq" || "${quant}" == "derisked-fitq" ]]; then
      tp="2"
    else
      tp="4"
    fi
  fi
  case "${tp}" in
    1|2|4) ;;
    *)
      printf '[start] TP must be 1, 2, or 4 (got %q)\n' "${tp}" >&2
      return 1
      ;;
  esac

  if [[ "${model}" == "nano" && "${tp}" == "4" ]]; then
    printf '[start] Nano has no TP=4 preset. Use ./start.sh flash --tp 4 for the full Flash checkpoint.\n' >&2
    return 1
  fi
  if [[ "${model}" == "nano" && "${tp}" != "1" && "${tp}" != "2" ]]; then
    printf '[start] Nano TP must be 1 or 2 (got %q)\n' "${tp}" >&2
    return 1
  fi

  if [[ "${local_p2p}" == "1" && "${model}" != "flash" ]]; then
    printf '[start] --local-p2p is the single-host Flash path. Nano TP=2 uses the Spark cluster: ./start.sh nano --tp 2\n' >&2
    return 1
  fi
  if [[ "${local_p2p}" == "1" && "${tp}" != "2" ]]; then
    printf '[start] --local-p2p is TP=2 on one machine (got TP=%s)\n' "${tp}" >&2
    return 1
  fi
  if [[ "${local_p2p}" == "1" && "${quant}" != "fitq" && "${quant}" != "derisked-fitq" && "${explicit_weights}" != "1" ]]; then
    printf '[start] Full Flash weights do not fit on two GPUs in one machine. Use --quant fitq or --quant derisked-fitq, or pass --model-dir.\n' >&2
    return 1
  fi
  if [[ "${model}" == "flash" && "${tp}" == "2" && "${local_p2p}" != "1" \
        && ( "${quant}" == "lossless" || "${quant}" == "derisked" ) \
        && "${explicit_weights}" != "1" ]]; then
    printf '[start] Full Flash weights (~241 GiB) do not fit on 2 Sparks. Use --quant fitq or --quant derisked-fitq.\n' >&2
    return 1
  fi

  # shellcheck disable=SC2034
  NC_MODEL="${model}"
  # shellcheck disable=SC2034
  NC_QUANT="${quant}"
  # shellcheck disable=SC2034
  NC_TP="${tp}"
  # shellcheck disable=SC2034
  NC_ACTION="${action}"

  unset NANO_TP2 NC_VARIANT_LOCAL_P2P \
    NC_PRESET_HF_REPO NC_PRESET_MODEL_DIR NC_PRESET_MODEL_NAME \
    NC_PRESET_MAX_SEQ_LEN NC_PRESET_MAX_SLOTS NC_PRESET_HTTP_WORKERS \
    NC_PRESET_KV_POOL_PAGES

  if [[ "${model}" == "nano" && "${tp}" == "1" ]]; then
    NC_IMPL="single"
    unset QUANT FITQ DERISKED
    return 0
  fi

  if [[ "${local_p2p}" == "1" ]]; then
    NC_IMPL="local"
    export TP="${tp}"
    export NC_LOCAL_P2P=1
    export NC_VARIANT_LOCAL_P2P=1
    export NC_PRESET_MAX_SEQ_LEN="${NC_PRESET_MAX_SEQ_LEN:-1048576}"
    export NC_PRESET_MAX_SLOTS="${NC_PRESET_MAX_SLOTS:-4}"
    export NC_PRESET_HTTP_WORKERS="${NC_PRESET_HTTP_WORKERS:-2}"
    export NC_PRESET_KV_POOL_PAGES="${NC_PRESET_KV_POOL_PAGES:-6400}"
    if [[ "${quant}" == "derisked-fitq" ]]; then
      export NC_PRESET_HF_REPO="${NC_PRESET_HF_REPO:-Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw}"
      export NC_PRESET_MODEL_DIR="${NC_PRESET_MODEL_DIR:-${HOME}/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw}"
      export NC_PRESET_MODEL_NAME="${NC_PRESET_MODEL_NAME:-NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw}"
    else
      export NC_PRESET_HF_REPO="${NC_PRESET_HF_REPO:-Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw}"
      export NC_PRESET_MODEL_DIR="${NC_PRESET_MODEL_DIR:-${HOME}/models/hf/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw}"
      export NC_PRESET_MODEL_NAME="${NC_PRESET_MODEL_NAME:-NemoChonk-Flash-422B-FITQ2-3.5bpw}"
    fi
    unset NANO_TP2
    return 0
  fi

  NC_IMPL="cluster"
  export TP="${tp}"
  unset NC_LOCAL_P2P NC_VARIANT_LOCAL_P2P
  if [[ "${model}" == "nano" ]]; then
    export NANO_TP2=1
    export NC_USE_SYSTEMD="${NC_USE_SYSTEMD:-0}"
    unset QUANT FITQ DERISKED
    return 0
  fi

  unset NANO_TP2
  export QUANT="${quant}"
  return 0
}
