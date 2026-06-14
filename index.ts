// ws://3.238.106.5:8000/ws?password=logdy_dev_2026

const url = "ws://18.206.162.10:8001/ws?password=logdy_dev_2026"

const ws = new WebSocket(url)

ws.onopen = () => {
    console.log("WebSocket connection opened")
}

ws.onmessage = (event) => {
    const json = JSON.parse(event.data)
    if (json.message_type === "log_bulk") {
        for (const log of json.messages) {
            const content = log.content
            // si content tiene msg_type=Alarm dentro de su contenido
            // example content INFO mdvr_server::handler: message received session_id=62cb50b7-05bf-42a8-a0b9-46172790676a msg_type=Alarm msg_id_str=0x0200 msg_id_name=location payload={"alt":0,"direction":0,"extras_count":15,"lat":0,"lon":0,"speed":0,"time":"26/06/14 08:32:42","video_alarm":{"channel_count":1,"channels":[3]},"video_occlusion":{"channel_count":0,"channels":[]},"video_signal_loss":{"channel_count":0,"channels":[]}} device_id=Some("00000000014482603042") protocol=jt808
            if (content.includes('msg_type=Alarm')) {
                const payloadStart = content.indexOf('payload=')
                if (payloadStart !== -1) {
                    const payloadStr = content.slice(payloadStart + 8)
                    const deviceIdEnd = payloadStr.indexOf(' device_id=')
                    const jsonStr = deviceIdEnd !== -1 ? payloadStr.slice(0, deviceIdEnd) : payloadStr
                    try {
                        const payload = JSON.parse(jsonStr)
                        const lat = payload.lat / 1000000
                        const lon = payload.lon / 1000000
                        const alarmTime =
                            payload.time ??
                            log.timestamp ??
                            log.time ??
                            log.date ??
                            'unknown time'
                        console.log(`Alarm location: lat=${lat}, lon=${lon}, time=${alarmTime}`)
                    } catch (e) {
                        console.error('Failed to parse alarm payload:', jsonStr)
                    }
                }
            }
        }
    }
}

ws.onclose = () => {
    console.log("WebSocket connection closed")
}
