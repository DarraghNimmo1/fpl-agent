# AWS Lambda image: the fplagent package plus llama.cpp for running Llama on CPU.
FROM public.ecr.aws/lambda/python:3.12

RUN dnf install -y gcc gcc-c++ cmake make && dnf clean all

# Build llama.cpp for generic x86-64 with AVX2, not for whatever CPU the build box has,
# because Lambda may run us on a different one.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
RUN pip install --no-cache-dir "llama-cpp-python>=0.3,<0.4" boto3

COPY pyproject.toml README.md ${LAMBDA_TASK_ROOT}/
COPY src ${LAMBDA_TASK_ROOT}/src
RUN pip install --no-cache-dir ${LAMBDA_TASK_ROOT}

CMD ["fplagent.lambda_handler.handler"]
