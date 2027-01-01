# racing-game

多人互动赛车游戏：低多边形 3D 多人联机赛车。

- 在线玩：https://tuziki.com/race/
- 同步：WebTransport 数据报（HTTP/3 QUIC/UDP 8443）主通道 + WebSocket 兜底，60Hz snapshot，二进制协议
- 客户端：client/（React + Three.js）
- 同步服务器：sync-server/（Go，gorilla/websocket + quic-go/webtransport-go）
- 发布流程：Space 改完 -> 打包单文件发布 tuziki.com/race -> 同步本仓库
