#! /bin/bash

# This script assumes that we have initialized the appropriate python
# environment ahead of time and that we just need to execute the various Python
# scripts in order.

# The raters we are running over:
VENTRAL_RATERS=(R1 R2 R3 R4 R5)
DORSAL_RATERS=(R1 R6 R7 R8 R9 R10)
declare -A RATERS_KEY
RATERS_KEY[R1]="BrendaQiu"
RATERS_KEY[R2]="JiyeongHa"
RATERS_KEY[R3]="bogengsong"
RATERS_KEY[R4]="lindazelinzhao"
RATERS_KEY[R5]="nourahboujaber"
RATERS_KEY[R6]="Annie-lsc"
RATERS_KEY[R7]="mominbashir"
RATERS_KEY[R8]="oadesiyan"
RATERS_KEY[R9]="qiutan6li"
RATERS_KEY[R10]="sc5992"

# The input and output directories!
# If DATA_PATH is already defined, it is used; otherwise, we assume we should be
# operating in the current directory.
HCPANNOT_DATA_PATH="${HCPANNOT_DATA_PATH:-$PWD}"

# Die function for errors:
function die {
    echo "$*"
    exit 1
}

# Make sure we're in the repository directory above the scripts directory.
SCRIPT_DIR=`cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd`
cd "$SCRIPT_DIR"
[ -r ./proc_raters.py ] && [ -r ./proc_means.py ] \
    || die "scripts must be in the same directory together when run"

# Figure out which region we are processing.
region="$1"
if [ "$1" = "ventral" ]
then RATERS=(${VENTRAL_RATERS[@]})
elif [ "$1" = "dorsal" ]
then RATERS=(${DORSAL_RATERS[@]})
else die "Syntax: proc_all.sh [ventral|dorsal] [options]"
fi
shift

# Before we run the python processing code, we need to rsync the rater
# directories over, assuming we're inside the docker image.
if [ -n "${HCPANNOT_DATA_BRANCH}" ]
then for r in "${RATERS[@]}"
     do gu="${RATERS_KEY[${r}]}"
        if ! [ -d "${HCPANNOT_DATA_BRANCH}/save/${gu}/" ]
        then die "No data-branch save dir for rater $r (${gu})"
        else mkdir -p "${HCPANNOT_DATA_PATH}/contours/${r}/"
             rsync -a --update \
                 "${HCPANNOT_DATA_BRANCH}/save/${gu}/" \
                 "${HCPANNOT_DATA_PATH}/contours/${r}/"
        fi
     done
fi

# (1) Process all the individual raters.
python proc_raters.py \
    "$region" \
    "$HCPANNOT_DATA_PATH" \
    "$@" --raters ${RATERS[@]}
# (2) Process the means.
python proc_means.py \
    "$region" \
    "$HCPANNOT_DATA_PATH" \
    "$@" --raters ${RATERS[@]}

# That's it!
exit 0
