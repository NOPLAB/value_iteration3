# Node B のベルマン更新の桁あふれ対策

対象は ROS 1 上流 `ryuichiueda/value_iteration` の
`a76551703b0e24e52c529a43f013f3c91138d9de`。このリポジトリは上流 C++
ソースを同梱していない。パッチは専用のチェックアウトにだけ適用する。

## RED → GREEN と別ディレクトリへのビルド

以下を CPU の Slurm 割り当て内で実行する。`patch_dir` にはこの README の
ディレクトリ、`out` には既存計測と重ならない共有ストレージ上の新規ディレクトリを指定する。
`vi_compare_ros1:noetic` は `vi_compare/docker/Dockerfile.ros1` の既存イメージ。
元のイメージには書き込まず、修正版は `out/catkin_ws` 内に出力する。

```bash
rev=a76551703b0e24e52c529a43f013f3c91138d9de
mkdir "$out"
git clone https://github.com/ryuichiueda/value_iteration.git "$out/ros-src"
git -C "$out/ros-src" checkout --detach "$rev"
# 未修正版では桁あふれケースが失敗する。
python3 "$patch_dir/test_node_b_overflow.py" "$out/ros-src"
git -C "$out/ros-src" apply --check "$patch_dir/node_b_wide_accum.patch"
git -C "$out/ros-src" apply "$patch_dir/node_b_wide_accum.patch"
python3 "$patch_dir/test_node_b_overflow.py" "$out/ros-src"
mkdir -p "$out/catkin_ws/src"
ln -s /src_value_iteration "$out/catkin_ws/src/value_iteration"
cpus=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
docker run --pull=never --rm --cpuset-cpus "$cpus" --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$out/catkin_ws:/catkin_ws" -v "$out/ros-src:/src_value_iteration:ro" \
  vi_compare_ros1:noetic bash -c \
  'set -e; source /opt/ros/noetic/setup.bash; cd /catkin_ws; catkin_make -j "$1" -DCMAKE_BUILD_TYPE=Release' \
  _ "$SLURM_CPUS_PER_TASK"
sha256sum "$out/catkin_ws/devel/lib/value_iteration/vi_node"
```

パッチは作用候補の後継値・ペナルティ・確率重みの積和を `unsigned __int128`
で計算し、従来どおり 18 bit 右シフトしてから、既存の `max_cost_`
で飽和させる。`valueIteration()` の最小値選択・初期値・停止条件は変更しない。
旧バイナリを使用したポスターの数値や打切りとは系列を分ける。
品質トレースとピーク RSS を採る実行は別バイナリ／別試行とし、参照候補は
修正版 Node B のコールド解（MAX 状態を含む全状態）および全状態のベルマン残差 0
と照合できた場合だけ品質計測に採用する。
