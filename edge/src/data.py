class Obj:
    def __init__(self,x1,y1,x2,y2,type,conf=None):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.type = type
        self.conf = conf  # model confidence 0..1, None if unknown

    def to_dict(self):
        return {
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
            "type": int(self.type),
        }

class Frame:
    def __init__(self,id,image, objs=None, ts=None):
        self.id = id
        self.image = image
        self.objs = objs
        self.ts = ts  # wall-clock time the frame arrived (time.time()), None if unknown

    #Metadata only; the image is sent separately as the encoded clip
    def to_dict(self):
        return {
            "id": int(self.id),
            "objs": [o.to_dict() for o in (self.objs or [])],
        }