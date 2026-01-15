from detect_people import process_video

count, level = process_video("sample.mp4")
print("People:", count)
print("Crowd Level:", level)
