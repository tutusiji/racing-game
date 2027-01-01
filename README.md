# racing-game

多人互动赛车游戏：低多边形 3D 多人联机赛车。

- 在线玩：https://tuziki.com/race/
- 同步：WebTransport 数据报（HTTP/3 QUIC/UDP 8443）主通道 + WebSocket 兜底，60Hz snapshot，二进制协议
- 客户端：client/（React + Three.js）
- 同步服务器：sync-server/（Go，gorilla/websocket + quic-go/webtransport-go）
- 发布流程：Space 改完 -> 打包单文件发布 tuziki.com/race -> 同步本仓库

## 构建

```bash
npm ci
npm run build   # 产出 dist/index.html 单文件（JS+CSS 内联）
```

push 到 main 会触发 GitHub Actions（`.github/workflows/build.yml`）自动构建并上传 artifact；
配置 secrets `RACE_SSH_KEY` / `RACE_HOST` / `RACE_USER` 后还会自动 scp 发布到服务器
`/opt/race-sync/www/index.html`，未配置则跳过 deploy。
