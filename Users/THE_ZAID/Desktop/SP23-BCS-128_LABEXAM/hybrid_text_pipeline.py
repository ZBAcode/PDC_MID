from mpi4py import MPI
from multiprocessing import Pool, cpu_count
from collections import Counter
import pandas as pd
import string
import time
import csv

# ---------------------------
# Tokenizer
def tokenize(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.split()

# Process a sub-chunk
def process_chunk(chunk):
    counter = Counter()
    for text in chunk:
        words = tokenize(text)
        counter.update(words)
    return counter

# ---------------------------
def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ---------------------------
    # Load dataset (only master)
    if rank == 0:
        df = pd.read_csv(r"C:\Users\THE_ZAID\Desktop\PDC_MIDTERM\reviews.csv")
        reviews = df['review'].tolist()
        sentiments = df['sentiment'].tolist()

        # Filter positive / negative reviews
        positive_reviews = [r for r, s in zip(reviews, sentiments) if s == 'positive']
        negative_reviews = [r for r, s in zip(reviews, sentiments) if s == 'negative']

        # Distribute data: rank0 -> positive, rank1 -> negative
        chunks = []
        for i in range(size):
            if i == 0:
                chunks.append(positive_reviews)
            elif i == 1:
                chunks.append(negative_reviews)
            else:
                chunks.append([])  # for extra ranks
    else:
        chunks = None

    # Scatter dataset to ranks
    my_chunk = comm.scatter(chunks, root=0)

    # ---------------------------
    # Local parallel processing (multiprocessing)
    start_local = time.time()
    n_workers = min(cpu_count(), 4)  # limit threads for safety

    if len(my_chunk) > 0:
        # Divide chunk for local workers
        chunk_size = len(my_chunk) // n_workers or 1
        sub_chunks = [my_chunk[i*chunk_size:(i+1)*chunk_size] for i in range(n_workers)]
        if len(my_chunk) > n_workers * chunk_size:
            sub_chunks[-1].extend(my_chunk[n_workers*chunk_size:])

        with Pool(processes=n_workers) as pool:
            sub_results = pool.map(process_chunk, sub_chunks)

        local_counter = Counter()
        for sub in sub_results:
            local_counter.update(sub)
    else:
        local_counter = Counter()

    local_time = time.time() - start_local

    # ---------------------------
    # Gather results at master
    all_counters = comm.gather(local_counter, root=0)
    all_times = comm.gather(local_time, root=0)
    all_lengths = comm.gather(len(my_chunk), root=0)

    # ---------------------------
    # Master node: merge and print summary
    if rank == 0:
        total_counter = Counter()
        for c in all_counters:
            total_counter.update(c)

        comm_overhead = sum(all_times) - max(all_times)
        total_time = max(all_times) + comm_overhead

        print("\n--- Hybrid NLP Summary ---")
        for i, (lines, t) in enumerate(zip(all_lengths, all_times)):
            sentiment = "positive" if i == 0 else "negative"
            print(f"Node {i} ({sentiment}): processed {lines} reviews in {t:.2f}s")

        print(f"Communication overhead: {comm_overhead:.2f}s")
        print(f"Hybrid total time: {total_time:.2f}s")

        seq_time = sum(all_times)
        speedup = seq_time / total_time if total_time > 0 else 0
        print(f"Hybrid speedup: {speedup:.2f}x vs Sequential")

        top_words = total_counter.most_common(20)
        print("\nTop 20 combined words:")
        print(", ".join([f"{w}({c})" for w, c in top_words]))

        # Save to CSV
        with open(r"C:\Users\THE_ZAID\Desktop\PDC_MIDTERM\hybrid_output.csv", "w", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Word", "Count"])
            writer.writerows(top_words)
        print("\nTop words saved to hybrid_output.csv")

# ---------------------------
if __name__ == "__main__":
    main()
