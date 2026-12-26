# FastAPI docs evaluation

165 questions over 680 chunks from the FastAPI 0.168.5 tutorial and deployment docs. Generator: extractive. Models: `BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`, cutoff 0.5. Median search time: 783 ms on a laptop.

The tuning set was used to choose the offline answerer's settings, so its score is optimistic. The held-out and fresh sets were not; the fresh questions were written later, on other pages.

## Fresh set: 50 answerable, 15 out of scope

| Metric | Baseline | CiteGuard, word overlap | CiteGuard |
|---|---|---|---|
| Passage with the fact is in the top 5 | 88% | 94% | 94% |
| Answer quotes the expected fact | 22% | 40% | 60% |
| Answerable questions refused | 0% | 8% | 8% |
| Out-of-scope questions refused | 0% | 87% | 93% |

## Held-out set: 40 answerable, 10 out of scope

| Metric | Baseline | CiteGuard, word overlap | CiteGuard |
|---|---|---|---|
| Passage with the fact is in the top 5 | 90% | 98% | 98% |
| Answer quotes the expected fact | 68% | 75% | 75% |
| Answerable questions refused | 0% | 5% | 5% |
| Out-of-scope questions refused | 0% | 80% | 80% |

## Tuning set: 40 answerable, 10 out of scope

| Metric | Baseline | CiteGuard, word overlap | CiteGuard |
|---|---|---|---|
| Passage with the fact is in the top 5 | 95% | 100% | 100% |
| Answer quotes the expected fact | 55% | 55% | 80% |
| Answerable questions refused | 0% | 2% | 2% |
| Out-of-scope questions refused | 0% | 60% | 70% |

## Every question

| ID | Set | Question | Top score | Result |
|---|---|---|---|---|
| f001 | held-out | What three things make up an origin? | 0.783 | ✅ correct fact |
| f002 | tuning | Can I use the "*" wildcard for allowed origins when my frontend sends cookies? | 0.998 | ❌ wrong quote, right passage found |
| f003 | held-out | Which class do I use to configure CORS? | 0.969 | ✅ correct fact |
| f004 | tuning | What is a CORS preflight request? | 1.000 | ✅ correct fact |
| f005 | held-out | How do I serve static files from a directory? | 1.000 | ✅ correct fact |
| f006 | tuning | What does mounting an application mean? | 1.000 | ✅ correct fact |
| f007 | held-out | Are routes from a mounted app included in the main app's OpenAPI docs? | 0.998 | ✅ correct fact |
| f008 | tuning | When do background tasks run relative to the response? | 0.990 | ✅ correct fact |
| f009 | held-out | Which method registers a background task? | 0.959 | ✅ correct fact |
| f010 | tuning | What should I use instead of BackgroundTasks for heavy computation in other processes? | 0.999 | ✅ correct fact |
| f011 | held-out | Can a background task function be a normal def instead of async def? | 1.000 | ❌ wrong quote, right passage found |
| f012 | tuning | What is a middleware? | 0.999 | ✅ correct fact |
| f013 | held-out | Which decorator creates a middleware? | 0.997 | ✅ correct fact |
| f014 | tuning | If I add several middlewares, which one is outermost? | 0.998 | ✅ correct fact |
| f015 | held-out | Why use perf_counter instead of time.time for measuring process time? | 0.993 | ✅ correct fact |
| f016 | tuning | Which package must be installed to receive uploaded files? | 0.985 | ✅ correct fact |
| f017 | held-out | What happens to an uploaded file larger than the in-memory limit with UploadFile? | 0.949 | ✅ correct fact |
| f018 | tuning | What encoding is used for forms that include files? | 0.999 | ✅ correct fact |
| f019 | held-out | Which UploadFile attribute holds the original file name? | 0.996 | ❌ wrong quote, right passage found |
| f020 | tuning | How do I make a file upload optional? | 1.000 | ✅ correct fact |
| f021 | held-out | Which parameter sets the HTTP status code of a response? | 0.999 | ✅ correct fact |
| f022 | tuning | What do status codes from 100 to 199 mean? | 0.999 | ✅ correct fact |
| f023 | held-out | What does status code 201 mean? | 0.997 | ✅ correct fact |
| f024 | tuning | What library performs the data validation under the hood? | 0.999 | ✅ correct fact |
| f025 | held-out | Why must /users/me be declared before /users/{user_id}? | 0.998 | ✅ correct fact |
| f026 | tuning | How do I restrict a path parameter to predefined values? | 0.996 | ✅ correct fact |
| f027 | held-out | At which URL is the ReDoc documentation? | 0.987 | ✅ correct fact |
| f028 | tuning | How can a path parameter contain a file path with slashes? | 0.999 | ❌ wrong quote, right passage found |
| f029 | held-out | How do I declare an optional query parameter? | 1.000 | ✅ correct fact |
| f030 | tuning | How do I make a query parameter required? | 1.000 | ✅ correct fact |
| f031 | held-out | Which values are converted to False for a bool query parameter? | 0.999 | ✅ correct fact |
| f032 | tuning | What character separates query parameters in a URL? | 0.998 | ✅ correct fact |
| f033 | held-out | How does FastAPI map a user_agent variable to the User-Agent header? | 0.923 | ✅ correct fact |
| f034 | tuning | How do I disable the underscore to hyphen conversion for headers? | 1.000 | ✅ correct fact |
| f035 | held-out | How are duplicate headers received? | 1.000 | ❌ wrong quote, right passage found |
| f036 | tuning | Which package must be installed to use TestClient? | 0.751 | ✅ correct fact |
| f037 | held-out | What prefix should test function names have? | 0.233 | ❌ refused |
| f038 | tuning | How do I pass a JSON body in a test request? | 0.998 | ✅ correct fact |
| f039 | held-out | How is a UUID represented in requests and responses? | 0.996 | ✅ correct fact |
| f040 | tuning | How is a datetime.timedelta represented in requests? | 0.995 | ✅ correct fact |
| f041 | held-out | How is a Decimal handled in requests and responses? | 0.915 | ✅ correct fact |
| f042 | tuning | How is a frozenset treated in requests? | 0.781 | ✅ correct fact |
| f043 | held-out | Which class do I inherit from to declare a request body model? | 0.999 | ✅ correct fact |
| f044 | tuning | Can I send a body with a GET request? | 0.999 | ✅ correct fact |
| f045 | held-out | How does FastAPI decide a parameter is a query parameter rather than a body? | 0.997 | ❌ wrong quote, right passage found |
| f046 | tuning | How do I return an HTTP error to the client? | 0.999 | ❌ wrong quote, right passage found |
| f047 | held-out | Do I return or raise an HTTPException? | 1.000 | ✅ correct fact |
| f048 | tuning | What exception is raised internally when a request contains invalid data? | 1.000 | ✅ correct fact |
| f049 | held-out | How does FastAPI's HTTPException differ from Starlette's? | 0.999 | ✅ correct fact |
| f050 | tuning | What status code range means there was an error from the client? | 1.000 | ✅ correct fact |
| f051 | held-out | How do I disable the Swagger UI? | 1.000 | ❌ wrong quote, right passage found |
| f052 | tuning | What is the default URL of the OpenAPI schema? | 1.000 | ✅ correct fact |
| f053 | held-out | How do I disable the OpenAPI schema completely? | 1.000 | ✅ correct fact |
| f054 | tuning | What controls the order of tags in the docs UI? | 0.983 | ✅ correct fact |
| f055 | held-out | Which class groups path operations across multiple files? | 0.989 | ❌ wrong quote, right passage found |
| f056 | tuning | What do two dots mean in a relative import? | 0.862 | ❌ wrong quote, right passage found |
| f057 | held-out | Can I include one APIRouter in another? | 0.999 | ✅ correct fact |
| f058 | tuning | Is there a performance cost to including routers? | 0.354 | ❌ refused |
| f059 | held-out | Can the same router be included more than once? | 0.997 | ✅ correct fact |
| f060 | tuning | Which class does FastAPI inherit from? | 0.999 | ✅ correct fact |
| f061 | held-out | What is OpenAPI? | 1.000 | ✅ correct fact |
| f062 | tuning | Which HTTP method is normally used to create data? | 1.000 | ✅ correct fact |
| f063 | held-out | What can a path operation function return? | 0.998 | ❌ passage not found |
| f064 | tuning | If I set both a return type and response_model, which one wins? | 0.994 | ✅ correct fact |
| f065 | held-out | How do I leave default values out of the response? | 0.931 | ❌ wrong quote, right passage found |
| f066 | tuning | How do I turn off response model generation? | 0.997 | ✅ correct fact |
| f067 | held-out | Which package is needed for EmailStr? | 0.027 | ❌ refused |
| f068 | tuning | What happens if I pass a list instead of a set to response_model_include? | 0.998 | ✅ correct fact |
| f069 | held-out | In which version was support for Annotated added? | 0.997 | ✅ correct fact |
| f070 | tuning | How do I mark a query parameter as deprecated? | 0.999 | ✅ correct fact |
| f071 | held-out | How do I hide a query parameter from the OpenAPI schema? | 1.000 | ✅ correct fact |
| f072 | tuning | How do I use a query parameter name that isn't a valid Python name? | 0.999 | ❌ wrong quote, right passage found |
| f073 | held-out | Should I pin the version of Starlette? | 1.000 | ✅ correct fact |
| f074 | tuning | What kind of changes are in a PATCH version? | 0.997 | ✅ correct fact |
| f075 | held-out | What test coverage does FastAPI keep? | 0.998 | ✅ correct fact |
| f076 | tuning | How do I start multiple worker processes? | 1.000 | ❌ wrong quote, right passage found |
| f077 | held-out | How long before a certificate expires? | 0.995 | ✅ correct fact |
| f078 | tuning | Which port does HTTPS use by default? | 0.999 | ❌ wrong quote, right passage found |
| f079 | held-out | How can one server have several HTTPS certificates? | 0.995 | ✅ correct fact |
| f080 | tuning | Which production server comes with FastAPI? | 0.999 | ✅ correct fact |
| n01 | held-out | How do I add a WebSocket endpoint? | 0.000 | ✅ refused |
| n02 | tuning | How do I mount a GraphQL API with Strawberry? | 0.000 | ✅ refused |
| n03 | held-out | What is the price of FastAPI Cloud per month? | 0.007 | ✅ refused |
| n04 | tuning | How do I connect FastAPI to MongoDB? | 0.610 | ✅ refused |
| n05 | held-out | How do I write a Django REST serializer? | 0.007 | ✅ refused |
| n06 | tuning | Who won the 2022 football World Cup? | 0.000 | ✅ refused |
| n07 | held-out | How do I deploy FastAPI to AWS Lambda with Mangum? | 0.895 | ❌ answered |
| n08 | tuning | Does FastAPI support gRPC? | 0.386 | ✅ refused |
| n09 | held-out | How do I set up rate limiting per user? | 0.004 | ✅ refused |
| n10 | tuning | How do I configure Celery beat schedules? | 0.001 | ✅ refused |
| n11 | held-out | What is the maximum number of routes an app can have? | 0.010 | ✅ refused |
| n12 | tuning | How do I upload a file to Amazon S3? | 0.166 | ✅ refused |
| n13 | held-out | How do I render Jinja2 templates? | 0.000 | ✅ refused |
| n14 | tuning | How do I create an Alembic migration? | 0.984 | ❌ answered |
| n15 | held-out | How do I send push notifications to iOS? | 0.019 | ✅ refused |
| n16 | tuning | What salary does a FastAPI developer earn? | 0.006 | ✅ refused |
| n17 | held-out | How do I use FastAPI with Flutter? | 0.868 | ❌ answered |
| n18 | tuning | How do I enable HTTP/3 in Uvicorn? | 0.920 | ❌ answered |
| n19 | held-out | How do I configure Kafka consumers? | 0.002 | ✅ refused |
| n20 | tuning | What is the default request timeout in seconds? | 0.903 | ❌ answered |
| g01 | fresh | How long does a container keep running? | 0.499 | ❌ refused |
| g02 | fresh | Where in the Dockerfile should the frequently changing app code be copied? | 0.978 | ❌ wrong quote, right passage found |
| g03 | fresh | Which command serves a FastAPI app in a single file inside a container? | 0.993 | ✅ correct fact |
| g04 | fresh | Can one Uvicorn process serve several clients at the same time? | 1.000 | ✅ correct fact |
| g05 | fresh | What can happen to a running process if my connection to the remote server is lost? | 0.998 | ✅ correct fact |
| g06 | fresh | How many components can handle the port on the public IP? | 0.645 | ✅ correct fact |
| g07 | fresh | Does FastAPI require a relational database? | 0.999 | ✅ correct fact |
| g08 | fresh | What does table=True tell SQLModel? | 0.997 | ✅ correct fact |
| g09 | fresh | What does the SQLModel engine hold? | 0.991 | ✅ correct fact |
| g10 | fresh | Who should decide the id of a new record? | 0.037 | ❌ refused |
| g11 | fresh | How should passwords be stored? | 0.819 | ❌ wrong quote, right passage found |
| g12 | fresh | How do I make a body parameter optional? | 1.000 | ✅ correct fact |
| g13 | fresh | How does FastAPI treat a singular value that has no explicit Body declaration? | 0.994 | ✅ correct fact |
| g14 | fresh | What is the Body equivalent of Query and Path for? | 0.996 | ✅ correct fact |
| g15 | fresh | What type of keys does JSON support? | 0.813 | ❌ passage not found |
| g16 | fresh | How deeply can models be nested? | 0.998 | ✅ correct fact |
| g17 | fresh | Which HTTP method replaces existing data? | 0.995 | ✅ correct fact |
| g18 | fresh | Which HTTP method is for partial updates? | 0.998 | ✅ correct fact |
| g19 | fresh | Which Pydantic parameter helps with partial updates? | 0.999 | ✅ correct fact |
| g20 | fresh | Which function converts a Pydantic model to JSON-compatible data? | 1.000 | ❌ wrong quote, right passage found |
| g21 | fresh | What is a datetime converted to for JSON? | 0.996 | ✅ correct fact |
| g22 | fresh | Does jsonable_encoder return a string of JSON? | 0.999 | ❌ wrong quote, right passage found |
| g23 | fresh | Which method returns a dict with a Pydantic model's data? | 1.000 | ✅ correct fact |
| g24 | fresh | In a Union response, which type should be listed first? | 0.998 | ✅ correct fact |
| g25 | fresh | Which FastAPI version started using OpenAPI 3.1.0? | 0.995 | ❌ wrong quote, right passage found |
| g26 | fresh | Is the OpenAPI-specific examples field a dict or a list? | 0.999 | ✅ correct fact |
| g27 | fresh | Where can I write a long description for a path operation? | 0.999 | ✅ correct fact |
| g28 | fresh | Which parameter sets the description of the response? | 0.999 | ✅ correct fact |
| g29 | fresh | How can I keep tag names consistent in a big application? | 0.929 | ✅ correct fact |
| g30 | fresh | Which class does Form inherit from? | 0.961 | ❌ passage not found |
| g31 | fresh | What value does a checked checkbox send by default? | 0.998 | ✅ correct fact |
| g32 | fresh | Since which version can Pydantic models declare form fields? | 0.999 | ❌ wrong quote, right passage found |
| g33 | fresh | How do I reject form fields that are not in the model? | 0.996 | ✅ correct fact |
| g34 | fresh | Since which version can Pydantic models declare query parameters? | 1.000 | ❌ wrong quote, right passage found |
| g35 | fresh | Which media type do Server-Sent Events use? | 0.994 | ❌ wrong quote, right passage found |
| g36 | fresh | Which response class streams Server-Sent Events? | 0.998 | ✅ correct fact |
| g37 | fresh | Which browser API natively supports SSE? | 0.999 | ✅ correct fact |
| g38 | fresh | What is the default value of the fallback argument in app.frontend? | 0.996 | ✅ correct fact |
| g39 | fresh | How do I stop FastAPI checking the frontend directory at creation? | 0.998 | ✅ correct fact |
| g40 | fresh | What do I use to declare a dependency in a path operation function? | 0.999 | ❌ wrong quote, right passage found |
| g41 | fresh | When does code after yield in a dependency run? | 0.993 | ❌ wrong quote, right passage found |
| g42 | fresh | What should I do after catching an exception in a dependency with yield? | 0.999 | ✅ correct fact |
| g43 | fresh | How deep can sub-dependencies go? | 0.989 | ✅ correct fact |
| g44 | fresh | How do I run a dependency whose return value I don't need? | 0.999 | ❌ wrong quote, right passage found |
| g45 | fresh | What does the tokenUrl parameter contain? | 0.505 | ❌ wrong quote, right passage found |
| g46 | fresh | What extra package do I need for RSA or ECDSA signatures? | 0.157 | ❌ refused |
| g47 | fresh | Which algorithm signs the JWT token in the example? | 0.999 | ✅ correct fact |
| g48 | fresh | What happens when authenticate_user gets a username that doesn't exist? | 0.988 | ❌ passage not found |
| g49 | fresh | Which class enforces the grant type strictly? | 0.176 | ❌ refused |
| g50 | fresh | What must the token response contain besides the token type? | 0.994 | ❌ wrong quote, right passage found |
| m01 | fresh | How do I deploy with Kubernetes Helm charts? | 0.781 | ✅ refused |
| m02 | fresh | How do I add two-factor authentication by SMS? | 0.001 | ✅ refused |
| m03 | fresh | How do I use Firebase authentication? | 0.006 | ✅ refused |
| m04 | fresh | What is the uptime guarantee of FastAPI Cloud? | 0.208 | ✅ refused |
| m05 | fresh | How do I stream video with RTSP? | 0.085 | ✅ refused |
| m06 | fresh | How do I connect to Redis for caching? | 0.001 | ✅ refused |
| m07 | fresh | How do I write a custom Pydantic Rust core plugin? | 0.559 | ❌ answered |
| m08 | fresh | Which IDE theme does the FastAPI author use? | 0.076 | ✅ refused |
| m09 | fresh | How do I send emails with SendGrid? | 0.004 | ✅ refused |
| m10 | fresh | How do I set up SAML single sign-on? | 0.001 | ✅ refused |
| m11 | fresh | How many downloads does FastAPI get per day? | 0.006 | ✅ refused |
| m12 | fresh | How do I profile memory leaks with tracemalloc? | 0.000 | ✅ refused |
| m13 | fresh | How do I add full-text search with Elasticsearch? | 0.000 | ✅ refused |
| m14 | fresh | How do I localize error messages into Hindi? | 0.000 | ✅ refused |
| m15 | fresh | What is the boiling point of water? | 0.000 | ✅ refused |
