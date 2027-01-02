#define TESTING
#include "run.c"

void assert_eq(int a, int b) {
    if (a != b) {
        printf("Assertion failed: %d != %d\n", a, b);
        exit(EXIT_FAILURE);
    }
}

void test_prompt_encoding(Tokenizer* tokenizer, char* prompt, int* expected_tokens, int num_expected_tokens) {
    // encode
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int));
    int num_prompt_tokens = 0; // the total number of prompt tokens
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);

    #if VERBOSITY == 1
    // print maybe
    printf("expected tokens:\n");
    for (int i = 0; i < num_expected_tokens; i++) printf("%d ", expected_tokens[i]);
    printf("\n");
    printf("actual tokens:\n");
    for (int i = 0; i < num_prompt_tokens; i++) printf("%d ", prompt_tokens[i]);
    printf("\n");
    #endif

    // verify
    assert_eq(num_prompt_tokens, num_expected_tokens);
    for (int i = 0; i < num_prompt_tokens; i++) {
        assert_eq(prompt_tokens[i], expected_tokens[i]);
    }

    #if VERBOSITY == 1
    printf("OK\n");
    printf("---\n");
    #endif
    free(prompt_tokens);
}

void test_prompt_encodings() {
    // let's verify that the Tokenizer works as expected

    char *tokenizer_path = "tokenizer.bin";
    int vocab_size = 32000;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, vocab_size);

    // test 0 (test the empty string) (I added this as a simple case)
    char *prompt0 = "";
    int expected_tokens0[] = {1};
    test_prompt_encoding(&tokenizer, prompt0, expected_tokens0, sizeof(expected_tokens0) / sizeof(int));

    // the tests below are taken from the Meta Llama 2 repo example code
    // https://github.com/facebookresearch/llama/blob/main/example_text_completion.py
    // and the expected tokens come from me breaking in the debugger in Python

    // test 1
    char *prompt = "I believe the meaning of life is";
    int expected_tokens[] = {1, 306, 4658, 278, 6593, 310, 2834, 338};
    test_prompt_encoding(&tokenizer, prompt, expected_tokens, sizeof(expected_tokens) / sizeof(int));

    // test 2
    char* prompt2 = "Simply put, the theory of relativity states that ";
    int expected_tokens2[] = {1, 3439, 17632, 1925, 29892, 278, 6368, 310, 14215, 537, 5922, 393, 29871};
    test_prompt_encoding(&tokenizer, prompt2, expected_tokens2, sizeof(expected_tokens2) / sizeof(int));

    // test 3
    char* prompt3 = "A brief message congratulating the team on the launch:\n\n        Hi everyone,\n\n        I just ";
    int expected_tokens3[] = {1, 319, 11473, 2643, 378, 629, 271, 18099, 278, 3815, 373, 278, 6826, 29901, 13, 13, 4706, 6324, 14332, 29892, 13, 13, 4706, 306, 925, 29871};
    test_prompt_encoding(&tokenizer, prompt3, expected_tokens3, sizeof(expected_tokens3) / sizeof(int));

    // test 4
    char* prompt4 = "Translate English to French:\n\n        sea otter => loutre de mer\n        peppermint => menthe poivrée\n        plush girafe => girafe peluche\n        cheese =>";
    int expected_tokens4[] = {1, 4103, 9632, 4223, 304, 5176, 29901, 13, 13, 4706, 7205, 4932, 357, 1149, 301, 449, 276, 316, 2778, 13, 4706, 1236, 407, 837, 524, 1149, 6042, 354, 772, 440, 29878, 1318, 13, 4706, 715, 1878, 330, 3055, 1725, 1149, 330, 3055, 1725, 4639, 28754, 13, 4706, 923, 968, 1149};
    test_prompt_encoding(&tokenizer, prompt4, expected_tokens4, sizeof(expected_tokens4) / sizeof(int));

    // memory and file handles cleanup
    free_tokenizer(&tokenizer);
}

void test_matmul() {
    // Cover scalar tail (<4), 4-wide remainder (4..15), 16-lane blocks (>=16),
    // mixed remainders, and model dimensions (including 172 where 172 % 16 == 12).
    const int ns[] = {0, 1, 2, 3, 4, 7, 12, 15, 16, 17, 19, 20, 21, 31, 32, 35, 64, 172, 288};
    const int ds[] = {1, 2, 3, 5, 4, 3,  4,  5,  4,  3,  5,  4,  3,  4,  3,  5,  8,   7,   9};
    const int num_cases = (int)(sizeof(ns) / sizeof(ns[0]));
    const float sentinel = -12345.5f;

    for (int c = 0; c < num_cases; c++) {
        int n = ns[c];
        int d = ds[c];
        float* x = (float*)malloc((size_t)(n > 0 ? n : 1) * sizeof(float));
        float* w = (float*)malloc((size_t)(d * n > 0 ? d * n : 1) * sizeof(float));
        float* out = (float*)malloc((size_t)(d + 2) * sizeof(float));
        out[0] = sentinel;
        out[d + 1] = sentinel;

        // Deterministic exact-integer inputs test every lane, merge term, and tail index
        // with zero rounding ambiguity.
        for (int j = 0; j < n; j++) {
            x[j] = (float)((j % 7) - 3);
        }
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < n; j++) {
                w[i * n + j] = (float)(((i * 13 + j * 5) % 11) - 5);
            }
        }
        matmul(out + 1, x, w, n, d);
        if (out[0] != sentinel || out[d + 1] != sentinel) {
            printf("matmul sentinel overwritten for n=%d d=%d\n", n, d);
            exit(EXIT_FAILURE);
        }
        for (int i = 0; i < d; i++) {
            double ref = 0.0;
            for (int j = 0; j < n; j++) {
                ref += (double)w[i * n + j] * (double)x[j];
            }
            if ((double)out[i + 1] != ref) {
                printf("matmul exact mismatch n=%d d=%d i=%d: got=%f ref=%f\n",
                       n, d, i, out[i + 1], ref);
                exit(EXIT_FAILURE);
            }
        }

        // Fractional inputs test bounded floating-point accuracy against double reference.
        for (int j = 0; j < n; j++) {
            x[j] = (float)(((j * 37 + 11) % 200) - 100) * 0.01f;
        }
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < n; j++) {
                w[i * n + j] = (float)(((i * 53 + j * 19 + 7) % 200) - 100) * 0.01f;
            }
        }
        matmul(out + 1, x, w, n, d);
        for (int i = 0; i < d; i++) {
            double ref = 0.0;
            for (int j = 0; j < n; j++) {
                ref += (double)w[i * n + j] * (double)x[j];
            }
            double diff = fabs((double)out[i + 1] - ref);
            if (diff > 1e-4) {
                printf("matmul fractional mismatch n=%d d=%d i=%d: got=%f ref=%f diff=%e\n",
                       n, d, i, out[i + 1], ref, diff);
                exit(EXIT_FAILURE);
            }
        }

        free(x);
        free(w);
        free(out);
    }
}

int main(int argc, char *argv[]) {
    test_prompt_encodings();
    test_matmul();
    printf("ALL OK\n");
}
