import os
import csv
import argparse
from my import apriori

def load_data(path, toy=False):
    if toy:
        return [[1, 3, 4], [2, 3, 5], [1, 2, 3, 5], [2, 5]]
    if not os.path.exists(path):
        raise Exception("no such file")

    with open(path, 'r') as f:
        reader = csv.reader(f, delimiter=' ')
        return [row for row in reader if row]

def write_output(results, path):
    if not results[0]:
        print("nothing found, try lower min_sup")
    with open(path, 'w', encoding='utf-8') as f:
        wr = csv.writer(f)
        for group in results[0]:
            for item in group:
                val = ' '.join(item) + f" ({results[1][item]})"
                wr.writerow([val])
    print("saved to", path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--min_sup', type=float, default=0.7)
    parser.add_argument('--infile', type=str, default='data/data.txt')
    parser.add_argument('--outfile', type=str, default='data/output.txt')
    parser.add_argument('--toy', action='store_true')
    args = parser.parse_args()

    data = load_data(args.infile, toy=args.toy)
    result = apriori(data, args.min_sup)
    write_output(result, args.outfile)

if __name__ == '__main__':
    main()