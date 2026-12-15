#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
pkg update -y
pkg install -y python ffmpeg
mkdir -p "$HOME/RVCStudio"
cp "$(dirname "$0")/server.py" "$HOME/RVCStudio/server.py"
cp "$(dirname "$0")/rvc_train_adapter.py" "$HOME/RVCStudio/rvc_train_adapter.py"
cat > "$HOME/RVCStudio/start.sh" <<'EOF'
#!/data/data/com.termux/files/usr/bin/bash
export RVC_STUDIO_HOME="$HOME/RVCStudio"
exec python "$HOME/RVCStudio/server.py"
EOF
chmod +x "$HOME/RVCStudio/start.sh"
echo "Installed. Start with: ~/RVCStudio/start.sh"
