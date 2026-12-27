#!/bin/bash -i

read_default(){
    local prompt=$1
    local default=$2
    local result

    if [[ -t 0 ]]; then
        read -rp "$prompt [$default]: " result
        echo "${result:-$default}"
    else
        echo "$default"
    fi
}

usage(){
    cat <<'EOF'
usage: bash install.sh ['<command>' ...]
       curl -fsSL https://raw.githubusercontent.com/voshch/Arena/lyrical/install.sh | bash -s ['<command>' ...]
       curl -fsSL https://raw.githubusercontent.com/voshch/Arena/lyrical/install.sh | bash -s -- --help

Installs Arena, then runs every <command> in its container, in order, up to the first one that fails.
Quote each command as one argument:
  bash install.sh 'arena feature mujoco install' 'arena feature planners add drlvo'

settings, as environment variables of bash:
  ARENA_WS_DIR      workspace folder (default ~/arena_ws, asked for in a terminal)
  ARENA_BRANCH      branch to install (default lyrical), its .ros-distro names the ROS 2 distro
  ARENA_REPO        repository to install from (default https://github.com/voshch/Arena.git)
EOF
}

run_commands(){
    local command rc
    while [ "$#" -gt 0 ]; do
        command=$1
        shift
        printf '\n==> %s\n' "$command"
        rc=0
        ( cd "$ARENA_WS_DIR" && source ./arena -c "$command" ) < /dev/null || rc=$?
        [ "$rc" -ne 0 ] || continue
        {
            printf '\ncommand failed (%s): %s\n' "$rc" "$command"
            echo "Arena itself is installed in $ARENA_WS_DIR. To go on, enter the container:"
            echo "  cd $ARENA_WS_DIR && source arena"
            echo 'and run what is left:'
            printf '  %s\n' "$command" "$@"
        } >&2
        return "$rc"
    done
}

main(){
    local arg
    for arg in "$@"; do
        case "$arg" in
            -h|--help) usage ; return 0 ;;
            -*) printf "unknown option '%s'\n\n" "$arg" >&2 ; usage >&2 ; return 2 ;;
        esac
    done
    local commands=("$@")
    set --

    set -e

    export ARENA_REPO=${ARENA_REPO:-https://github.com/voshch/Arena.git}
    export ARENA_BRANCH=${ARENA_BRANCH:-lyrical}

    # == read inputs ==
    echo 'Configuring Arena...'

    ARENA_WS_DIR=$(realpath "$(eval echo "$(read_default "Arena workspace directory" "${ARENA_WS_DIR:-~/arena_ws}")")")
    export ARENA_WS_DIR
    [ -t 0 ] || echo "installing into $ARENA_WS_DIR, set ARENA_WS_DIR to pick another folder"

    arena_lib="$ARENA_WS_DIR/src/Arena/_meta/docker/lib"
    # shellcheck source=_meta/docker/lib
    if [ -f "$arena_lib" ] && source "$arena_lib" && docker image inspect "$ARENA_IMAGE" > /dev/null 2>&1 ; then
        echo "found an existing image $ARENA_IMAGE for this workspace"
        case "$(read_default 'remove the existing install first? (y/N)' 'N')" in
            y|Y|yes|YES)
                if [ -e "$ARENA_WS_DIR/arena" ] ; then
                    ( cd "$ARENA_WS_DIR" && source ./arena uninstall -y ) \
                        || echo 'uninstall failed, continuing' >&2
                else
                    echo "no launcher at $ARENA_WS_DIR/arena, skipping uninstall" >&2
                fi
            ;;
        esac
    fi

    mkdir -p "$ARENA_WS_DIR"
    cd "$ARENA_WS_DIR"

    # set up
    mkdir -p src
    if [ ! -d src/Arena ]; then
        git clone "$ARENA_REPO" -b "$ARENA_BRANCH" src/Arena
    fi

    if [ ! -f src/Arena/.ros-distro ]; then
        echo "$ARENA_WS_DIR/src/Arena has no .ros-distro, so its branch names no ROS 2 distro: install a branch that has one (ARENA_BRANCH=lyrical)" >&2
        return 1
    fi
    ARENA_ROS_DISTRO=$(cat src/Arena/.ros-distro)
    export ARENA_ROS_DISTRO

    # shellcheck source=_meta/docker/lib
    source "$ARENA_WS_DIR/src/Arena/_meta/docker/lib"
    echo "installing ${ARENA_REPO}:${ARENA_BRANCH} on ROS 2 ${ARENA_ROS_DISTRO} as ${ARENA_IMAGE}"

    ln -rsf "$ARENA_WS_DIR/src/Arena/_meta/docker/source" ./arena
    ln -rsf "$ARENA_WS_DIR/src/Arena/_meta/tools/Arena.code-workspace" ./ws-arena.code-workspace

    echo 'Building Arena...'
    cd $ARENA_WS_DIR
    printf '%s\n' \
        'arena feature robots add jackal turtlebot mpo700 arm/ur' \
        'exit' \
    | source arena

    echo 'Installed Arena'
    run_commands "${commands[@]}"
    echo 'run the following to get started:'
    echo "  cd $ARENA_WS_DIR && source arena"
}

main "$@"
