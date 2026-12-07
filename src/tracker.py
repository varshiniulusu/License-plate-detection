def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2]-r[0]) * (r[3]-r[1])
    return x*y / max(1, area(a) + area(b) - x*y)


class Tracker:
    """Greedy one-to-one IoU matching within one video or camera session."""
    def __init__(self):
        self.frame = self.next_id = 0
        self.active = {}
        self.seen_ids = set()
        self.seen_numbers = set()

    def update(self, boxes):
        self.frame += 1
        self.active = {k:v for k,v in self.active.items() if self.frame-v[1] <= 12}
        pairs = sorted(((iou(box, prior), idx, key) for idx, box in enumerate(boxes)
                        for key, (prior, _) in self.active.items()), reverse=True)
        used, assigned = set(), {}
        for overlap, idx, key in pairs:
            if overlap >= .25 and idx not in assigned and key not in used:
                assigned[idx] = key
                used.add(key)
        ids = []
        for idx, box in enumerate(boxes):
            if idx not in assigned:
                self.next_id += 1
                assigned[idx] = self.next_id
            key = assigned[idx]
            self.active[key] = box, self.frame
            ids.append(key)
        return ids

    def first_read(self, track, number):
        if not number:
            return False
        fresh = track not in self.seen_ids and number not in self.seen_numbers
        self.seen_ids.add(track)
        if fresh:
            self.seen_numbers.add(number)
        return fresh

