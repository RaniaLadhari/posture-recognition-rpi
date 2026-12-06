import cv2, os, time
keys = {ord("s"): "standing", ord("t"): "sitting", ord("l"): "lying", ord("b"): "bending"}
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok: break
    cv2.putText(frame, "s=standing t=sitting l=lying b=bending q=quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("collect", frame)
    k = cv2.waitKey(1)
    if k == ord("q"): break
    if k in keys:
        path = f"dataset/{keys[k]}/own_{int(time.time()*1000)}.jpg"
        cv2.imwrite(path, frame); print("saved", path)
cap.release(); cv2.destroyAllWindows()
