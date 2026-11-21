class Obj:
    def __init__(self,x1,y1,x2,y2,type):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.type = type

class Frame:
    def __init__(self,id,image, objs=None):
        self.id = id
        self.image = image
        self.objs = objs