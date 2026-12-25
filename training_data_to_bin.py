from struct import Struct

record = Struct("71b")
with open("training_data.txt") as source, open("training_data.bin", "wb") as dest:
    for line in source:
        fields = line.replace("[", "").replace("]", "").replace(":", ",")
        dest.write(record.pack(*map(int, fields.split(","))))

    