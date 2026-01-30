import pandas as pd
from garmin_fit_sdk import Decoder, Stream
from datetime import timedelta


#stream = Stream.from_file("2026-01-03-10-45-20.fit")
stream = Stream.from_file("Klara/Activity/2026-01-03-16-10-00.fit")

decoder = Decoder(stream)
messages, errors = decoder.read()

print(errors)
print(messages)

print("Message types:", messages.keys())

# da dobiš laps
messages["lap_mesgs"][0]
messages["lap_mesgs"][0].keys()

messages["lap_mesgs"][1].get("total_distance")

messages["lap_mesgs"][0].get("total_timer_time")
messages["lap_mesgs"][1].get("total_timer_time")
messages["lap_mesgs"][1].get("total_time")



messages["lap_mesgs"][0].get("start_time")
start = messages["lap_mesgs"][0].get("start_time")
duration = messages["lap_mesgs"][0].get("total_elapsed_time")
end = start + timedelta(seconds=duration)
end
messages["lap_mesgs"][1].get("start_time")
messages["lap_mesgs"][2].get("start_time")
messages["lap_mesgs"][10].get("total_distance")

for m in messages["lap_mesgs"]:
    print(m.get("lap_trigger"))
len(messages["lap_mesgs"])
messages["record_mesgs"][0].keys()

messages["record_mesgs"][0].keys()

messages["record_mesgs"][0].get("timestamp")
messages["record_mesgs"][1000].get("timestamp")



records = messages["record_mesgs"]

#records[1000].get("enhanced_speed")
#len(records)


rows = []
for r in records:
    rows.append({
        "time": r.get("timestamp"),
        "heart_rate": r.get("heart_rate"),
        "distance_m": r.get("distance"),
        "speed_mps": r.get("enhanced_speed"),
    })

df = pd.DataFrame(rows)

print(df.head())
print(df.tail())
