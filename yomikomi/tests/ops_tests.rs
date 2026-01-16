use yk::{Result, Sample, Stream};
use yomikomi as yk;

#[test]
fn iter() -> Result<()> {
    let it = [vec![42u8, 13u8, 37u8], vec![3u8, 1, 4, 1, 5, 9, 2]];
    let stream = yk::stream::from_iter_a(it.into_iter(), "foo");
    let values = stream.collect()?;
    assert_eq!(values.len(), 2);
    let v0 = values[0].get("foo").unwrap().to_vec1::<u8>()?;
    assert_eq!(v0, [42u8, 13, 37]);
    Ok(())
}

#[test]
fn jsonl() -> Result<()> {
    let jsonl = yk::jsonl::FileReader::new("tests/samples.jsonl", 0, "text".to_string(), vec![])?;
    let values = jsonl.collect()?;
    assert_eq!(values.len(), 2);
    let v0 = values[0].get("text").unwrap().to_vec1::<u8>()?;
    let v0 = String::from_utf8(v0).unwrap();
    assert_eq!(v0, "this is some sample");
    assert_eq!(values[0].get("bytes_read").unwrap().to_vec0::<i64>()?, 45);
    assert_eq!(values[0].get("line_index").unwrap().to_vec0::<i64>()?, 0);
    let v1 = values[1].get("text").unwrap().to_vec1::<u8>()?;
    let v1 = String::from_utf8(v1).unwrap();
    assert_eq!(v1, "line1\nline2");
    assert_eq!(values[1].get("bytes_read").unwrap().to_vec0::<i64>()?, 85);
    assert_eq!(values[1].get("line_index").unwrap().to_vec0::<i64>()?, 1);

    let jsonl = yk::jsonl::FileReader::new("tests/samples.jsonl", 45, "text".to_string(), vec![])?;
    let values = jsonl.collect()?;
    assert_eq!(values.len(), 1);
    let v0 = values[0].get("text").unwrap().to_vec1::<u8>()?;
    let v0 = String::from_utf8(v0).unwrap();
    assert_eq!(v0, "line1\nline2");
    assert_eq!(values[0].get("bytes_read").unwrap().to_vec0::<i64>()?, 40);
    assert_eq!(values[0].get("line_index").unwrap().to_vec0::<i64>()?, 0);
    Ok(())
}

#[test]
fn sliding_window() -> Result<()> {
    // Without overlap
    let jsonl = yk::jsonl::FileReader::new("tests/samples.jsonl", 0, "text".to_string(), vec![])?;
    let sw = yk::sliding_window::SlidingWindow::new(jsonl, 4, 4, "text".to_string(), false)?;
    let values = sw.collect()?;
    assert_eq!(values.len(), 6);
    let values = values
        .iter()
        .map(|v| {
            let v = v.get("text").unwrap().to_vec1::<u8>()?;
            let v = String::from_utf8(v).unwrap();
            Ok(v)
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(values, ["this", " is ", "some", " sam", "line", "1\nli"]);

    // With overlap.
    let jsonl = yk::jsonl::FileReader::new("tests/samples.jsonl", 0, "text".to_string(), vec![])?;
    let sw = yk::sliding_window::SlidingWindow::new(jsonl, 4, 4, "text".to_string(), true)?;
    let values = sw.collect()?;
    let values = values
        .iter()
        .map(|v| {
            let v = v.get("text").unwrap().to_vec1::<u8>()?;
            let v = String::from_utf8(v).unwrap();
            Ok(v)
        })
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(values, ["this", " is ", "some", " sam", "plel", "ine1", "\nlin"]);
    Ok(())
}

#[test]
fn sliding_window2() -> Result<()> {
    let it = [
        vec![42u8, 13u8, 37u8],
        vec![3u8, 1, 4, 1, 5, 9, 2],
        vec![0u8],
        vec![42u8],
        vec![2u8, 7, 1, 8, 2, 8, 1, 8, 2, 8],
        vec![0u8],
        vec![42u8, 42u8],
        vec![2u8, 7, 1, 8],
        vec![2u8, 8, 1, 8, 2, 8],
    ];
    let stream = yk::stream::from_iter_a(it.clone().into_iter(), "foo");
    let stream = yk::sliding_window::SlidingWindow::new(stream, 3, 3, "foo".to_string(), false)?;
    let values = stream
        .collect()?
        .iter()
        .map(|v| v.get("foo").unwrap().to_vec1::<u8>())
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(
        values,
        [
            [42, 13, 37],
            [3, 1, 4],
            [1, 5, 9],
            [2, 7, 1],
            [8, 2, 8],
            [1, 8, 2],
            [2, 7, 1],
            [2, 8, 1],
            [8, 2, 8]
        ]
    );
    let stream = yk::stream::from_iter_a(it.into_iter(), "foo");
    let stream = yk::sliding_window::SlidingWindow::new(stream, 3, 3, "foo".to_string(), true)?;
    let values = stream
        .collect()?
        .iter()
        .map(|v| v.get("foo").unwrap().to_vec1::<u8>())
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(
        values,
        [
            [42, 13, 37],
            [3, 1, 4],
            [1, 5, 9],
            [2, 0, 42],
            [2, 7, 1],
            [8, 2, 8],
            [1, 8, 2],
            [8, 0, 42],
            [42, 2, 7],
            [1, 8, 2],
            [8, 1, 8]
        ]
    );
    Ok(())
}

#[test]
fn jsonl_with_objects() -> Result<()> {
    let jsonl = yk::jsonl::FileReader::new_multi(
        "tests/samples_with_objects.jsonl",
        0,
        Some(vec!["text".to_string(), "scores".to_string()]),
        vec![],
        false,
    )?;
    let values = jsonl.collect()?;
    assert_eq!(values.len(), 3);

    // Check first sample
    let text0 = values[0].get("text").unwrap().to_vec1::<u8>()?;
    let text0 = String::from_utf8(text0).unwrap();
    assert_eq!(text0, "sample one");

    let scores0 = values[0].get("scores").unwrap().to_vec1::<u8>()?;
    let scores0_str = String::from_utf8(scores0).unwrap();
    let scores0_json: serde_json::Value = serde_json::from_str(&scores0_str).unwrap();
    assert_eq!(scores0_json["stem"], 0.1);
    assert_eq!(scores0_json["wiki"], 0.95);
    assert_eq!(scores0_json["hum"], 0.05);
    assert_eq!(scores0_json["rand"], 0.3);

    // Check second sample
    let scores1 = values[1].get("scores").unwrap().to_vec1::<u8>()?;
    let scores1_str = String::from_utf8(scores1).unwrap();
    let scores1_json: serde_json::Value = serde_json::from_str(&scores1_str).unwrap();
    assert_eq!(scores1_json["stem"], 0.87);

    Ok(())
}

#[test]
fn pack_documents_basic() -> Result<()> {
    // Create samples with u32 tokens (like tokenizer output)
    let docs: Vec<Sample> = vec![
        [("text".to_string(), yk::Array::from(vec![101u32, 102, 103]))].into(),           // len 3
        [("text".to_string(), yk::Array::from(vec![201u32, 202, 203, 204, 205]))].into(), // len 5
        [("text".to_string(), yk::Array::from(vec![301u32, 302]))].into(),                // len 2
        [("text".to_string(), yk::Array::from(vec![401u32, 402, 403, 404]))].into(),      // len 4
    ];

    let stream = yk::stream::from_iter(docs.into_iter());
    let packed = yk::PackDocuments::new(
        stream,
        8,                    // sequence_length
        "text".to_string(),   // field
        0,                    // pad_token
        2,                    // eos_token
        10,                   // buffer_size (larger than num docs)
        false,                // drop_long
        true,                 // add_eos
    )?;

    let results = packed.collect()?;

    // With FFD packing and sequence_length=8:
    // Sorted by length (descending): Doc2(5), Doc4(4), Doc1(3), Doc3(2)
    //
    // Doc2 (5+1=6) -> bin0: [201,202,203,204,205,2] (remaining=2)
    // Doc4 (4+1=5) -> bin0 has 2, needs 5, doesn't fit -> new bin1: [401,402,403,404,2] (remaining=3)
    // Doc1 (3+1=4) -> bin0 has 2, needs 4, doesn't fit; bin1 has 3, needs 4, doesn't fit -> new bin2: [101,102,103,2] (remaining=4)
    // Doc3 (2+1=3) -> bin0 has 2, needs 3, doesn't fit; bin1 has 3, fits! -> bin1: [401,402,403,404,2,301,302,2]
    //
    // Final bins:
    // - bin0: [201,202,203,204,205,2,0,0] - Doc2 + padding
    // - bin1: [401,402,403,404,2,301,302,2] - Doc4 + Doc3
    // - bin2: [101,102,103,2,0,0,0,0] - Doc1 + padding

    assert_eq!(results.len(), 3);

    // Collect all results for easier checking
    let mut all_tokens: Vec<Vec<i64>> = results
        .iter()
        .map(|r| r.get("text").unwrap().to_vec1())
        .collect::<Result<_>>()?;
    all_tokens.sort(); // Sort to have deterministic order for comparison

    assert_eq!(all_tokens[0], vec![101, 102, 103, 2, 0, 0, 0, 0]);       // Doc1 + padding
    assert_eq!(all_tokens[1], vec![201, 202, 203, 204, 205, 2, 0, 0]);   // Doc2 + padding
    assert_eq!(all_tokens[2], vec![401, 402, 403, 404, 2, 301, 302, 2]); // Doc4 + Doc3

    // Check document_mask for the packed bin (Doc4 + Doc3)
    let packed_bin = results
        .iter()
        .find(|r| {
            let tokens: Vec<i64> = r.get("text").unwrap().to_vec1().unwrap();
            tokens == vec![401, 402, 403, 404, 2, 301, 302, 2]
        })
        .unwrap();

    let doc_mask: Vec<i64> = packed_bin.get("document_mask").unwrap().to_vec1()?;
    assert_eq!(doc_mask, vec![0, 0, 0, 0, 0, 1, 1, 1]); // First doc=0, second doc=1

    let pad_mask: Vec<i64> = packed_bin.get("padding_mask").unwrap().to_vec1()?;
    assert_eq!(pad_mask, vec![1, 1, 1, 1, 1, 1, 1, 1]); // No padding

    // Check cu_seqlens and max_seqlen for packed bin (Doc4=5 tokens + Doc3=3 tokens)
    let cu_seqlens: Vec<i64> = packed_bin.get("cu_seqlens").unwrap().to_vec1()?;
    assert_eq!(cu_seqlens, vec![0, 5, 8]); // [0, 5, 5+3]

    let max_seqlen: i64 = packed_bin.get("max_seqlen").unwrap().to_vec0()?;
    assert_eq!(max_seqlen, 5); // Doc4 is longest with 5 tokens (4 + EOS)

    // Check padding_mask for a bin with padding (Doc1)
    let padded_bin = results
        .iter()
        .find(|r| {
            let tokens: Vec<i64> = r.get("text").unwrap().to_vec1().unwrap();
            tokens == vec![101, 102, 103, 2, 0, 0, 0, 0]
        })
        .unwrap();

    let doc_mask: Vec<i64> = padded_bin.get("document_mask").unwrap().to_vec1()?;
    assert_eq!(doc_mask, vec![0, 0, 0, 0, -1, -1, -1, -1]); // Doc=0, padding=-1

    let pad_mask: Vec<i64> = padded_bin.get("padding_mask").unwrap().to_vec1()?;
    assert_eq!(pad_mask, vec![1, 1, 1, 1, 0, 0, 0, 0]); // Real tokens=1, padding=0

    // Check cu_seqlens for padded bin (Doc1=4 tokens)
    let cu_seqlens: Vec<i64> = padded_bin.get("cu_seqlens").unwrap().to_vec1()?;
    assert_eq!(cu_seqlens, vec![0, 4]); // Single doc with 4 tokens (3 + EOS)

    let max_seqlen: i64 = padded_bin.get("max_seqlen").unwrap().to_vec0()?;
    assert_eq!(max_seqlen, 4);

    Ok(())
}

#[test]
fn pack_documents_drop_long() -> Result<()> {
    // Test that documents longer than sequence_length are dropped when drop_long=true
    let docs: Vec<Sample> = vec![
        [("text".to_string(), yk::Array::from(vec![1u32, 2, 3]))].into(),           // len 3, fits
        [("text".to_string(), yk::Array::from(vec![100u32; 20]))].into(),           // len 20, too long
        [("text".to_string(), yk::Array::from(vec![4u32, 5]))].into(),              // len 2, fits
    ];

    let stream = yk::stream::from_iter(docs.into_iter());
    let packed = yk::PackDocuments::new(
        stream,
        8,                    // sequence_length
        "text".to_string(),
        0,                    // pad_token
        2,                    // eos_token
        10,
        true,                 // drop_long = true
        true,
    )?;

    let results = packed.collect()?;

    // Sorted by length: long doc (20), doc1 (3), doc3 (2)
    // Long doc is dropped
    // Doc1 (3+1=4) -> bin0: [1,2,3,2] (remaining=4)
    // Doc3 (2+1=3) -> bin0 has 4, fits! -> bin0: [1,2,3,2,4,5,2] (remaining=1)
    // Final: [1,2,3,2,4,5,2,0]

    assert_eq!(results.len(), 1);

    let tokens: Vec<i64> = results[0].get("text").unwrap().to_vec1()?;
    assert_eq!(tokens, vec![1, 2, 3, 2, 4, 5, 2, 0]);

    let doc_mask: Vec<i64> = results[0].get("document_mask").unwrap().to_vec1()?;
    assert_eq!(doc_mask, vec![0, 0, 0, 0, 1, 1, 1, -1]); // Doc0, Doc1, padding

    let pad_mask: Vec<i64> = results[0].get("padding_mask").unwrap().to_vec1()?;
    assert_eq!(pad_mask, vec![1, 1, 1, 1, 1, 1, 1, 0]);

    Ok(())
}

#[test]
fn pack_documents_truncate_long() -> Result<()> {
    // Test that documents longer than sequence_length are truncated when drop_long=false
    // Use distinct values so we can verify truncation takes the first N tokens
    let long_doc: Vec<u32> = (1..=20).collect(); // [1, 2, 3, ..., 20]
    let docs: Vec<Sample> = vec![
        [("text".to_string(), yk::Array::from(long_doc))].into(),
    ];

    let stream = yk::stream::from_iter(docs.into_iter());
    let packed = yk::PackDocuments::new(
        stream,
        8,                    // sequence_length
        "text".to_string(),
        0,                    // pad_token
        99,                   // eos_token
        10,
        false,                // drop_long = false (truncate instead)
        true,
    )?;

    let results = packed.collect()?;

    // Document should be truncated to 7 tokens + EOS = 8
    // Takes first 7 tokens [1,2,3,4,5,6,7] + EOS [99]
    assert_eq!(results.len(), 1);

    let tokens: Vec<i64> = results[0].get("text").unwrap().to_vec1()?;
    assert_eq!(tokens, vec![1, 2, 3, 4, 5, 6, 7, 99]);

    let doc_mask: Vec<i64> = results[0].get("document_mask").unwrap().to_vec1()?;
    assert_eq!(doc_mask, vec![0, 0, 0, 0, 0, 0, 0, 0]); // All belong to doc 0

    let pad_mask: Vec<i64> = results[0].get("padding_mask").unwrap().to_vec1()?;
    assert_eq!(pad_mask, vec![1, 1, 1, 1, 1, 1, 1, 1]); // No padding

    Ok(())
}
