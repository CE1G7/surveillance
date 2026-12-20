# TC-1 test configuration: second area, camera and area-scoped operator

Created through the API as administrator, because the seeded database carries a
single area and cross-area isolation then has nothing to test.

Areas before: 200 -> [{"id":1,"name":"North perimeter","description":"Demo area","camera_ids":[1,2]},{"id":2,"name":"TP5 Area Two","description":null,"camera_ids":[3]}]

POST /api/v1/areas -> 409 {"detail":"An area with that name already exists"}
POST /api/v1/cameras -> 422 {"detail":[{"loc":["body","area_id"],"msg":"Input should be a valid integer","type":"int_type"}]}
POST /api/v1/users -> 422 {"detail":[{"loc":["body","area_ids",0],"msg":"Input should be a valid integer","type":"int_type"}]}

area1 id = 1, area2 id = None, camera2 id = None, operator id = None
operator login -> 401

Tokens and the seed password are redacted throughout this directory.
