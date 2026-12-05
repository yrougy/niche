#!/bin/bash
# niche.sh — l'installateur écran du port cache-MoE niche (à la maya.sh de project-maya).
#   tools/niche.sh              l'écran complet : machine, modèles, build, calibrage, serveur
#   tools/niche.sh --plain      la même suite en texte brut (pipes, ssh sans écran)
# Textual vient des roues locales (tools/wheels) dans tools/.venv : rien n'est téléchargé.
# Le venv est (re)créé proprement s'il manque, s'il est partiel (pip absent — ex. création
# interrompue) ou s'il n'a pas textual ; il faut pour cela python3-venv (Debian/Ubuntu).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
if ! "$PY" -c "import textual" 2>/dev/null; then
    VENV="$HERE/.venv"
    PYVER=$("$PY" -c 'import sys; print(f"python{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || echo python3)
    if ! "$VENV/bin/python" -c "import textual" 2>/dev/null; then
        "$PY" -m venv --clear "$VENV" || {
            echo "venv impossible : installer $PYVER-venv (Debian/Ubuntu : sudo apt install $PYVER-venv)" >&2
            exit 1; }
        "$VENV/bin/pip" install -q --no-index --find-links "$HERE/wheels" textual || {
            echo "installation de textual depuis les roues a échoué — les re-générer :" >&2
            echo "  python3 -m pip download textual==8.2.8 -d tools/wheels" >&2; exit 1; }
    fi
    PY="$VENV/bin/python"
fi
exec "$PY" "$HERE/niche_tui.py" "$@"
