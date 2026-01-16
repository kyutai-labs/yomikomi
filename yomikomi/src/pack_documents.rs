use crate::{Array, Result, Sample, Stream};
use std::{cmp::Reverse, collections::VecDeque, sync::Mutex};

struct PartialSequence {
    tokens: Vec<i64>,
    document_ids: Vec<i64>,
    doc_lengths: Vec<i64>, // Length of each document (for cu_seqlens)
    num_documents: i64,
}

impl PartialSequence {
    fn new() -> Self {
        Self { tokens: vec![], document_ids: vec![], doc_lengths: vec![], num_documents: 0 }
    }

    fn remaining_capacity(&self, sequence_length: usize) -> usize {
        sequence_length.saturating_sub(self.tokens.len())
    }

    fn push_document(&mut self, tokens: &[i64], eos_token: Option<i64>) {
        let doc_id = self.num_documents;
        let eos_len = if eos_token.is_some() { 1 } else { 0 };
        let doc_len = (tokens.len() + eos_len) as i64;

        for &token in tokens {
            self.tokens.push(token);
            self.document_ids.push(doc_id);
        }
        if let Some(eos) = eos_token {
            self.tokens.push(eos);
            self.document_ids.push(doc_id);
        }

        self.doc_lengths.push(doc_len);
        self.num_documents += 1;
    }

    fn to_sample(&self, sequence_length: usize, pad_token: i64, field: &str) -> Result<Sample> {
        let mut tokens = self.tokens.clone();
        let mut document_ids = self.document_ids.clone();
        let mut padding_mask: Vec<i64> = vec![1; tokens.len()];

        while tokens.len() < sequence_length {
            tokens.push(pad_token);
            document_ids.push(-1);
            padding_mask.push(0);
        }

        // Compute cu_seqlens: cumulative sequence lengths [0, len0, len0+len1, ...]
        let mut cu_seqlens: Vec<i64> = Vec::with_capacity(self.doc_lengths.len() + 1);
        cu_seqlens.push(0);
        let mut cumsum = 0i64;
        for &len in &self.doc_lengths {
            cumsum += len;
            cu_seqlens.push(cumsum);
        }

        // max_seqlen: maximum document length in this packed sequence
        let max_seqlen = self.doc_lengths.iter().copied().max().unwrap_or(0);

        let mut sample = Sample::new();
        sample.insert(field.to_string(), Array::from(tokens));
        sample.insert("document_mask".to_string(), Array::from(document_ids));
        sample.insert("padding_mask".to_string(), Array::from(padding_mask));
        sample.insert("cu_seqlens".to_string(), Array::from(cu_seqlens));
        sample.insert("max_seqlen".to_string(), Array::from(max_seqlen));

        Ok(sample)
    }
}

struct PackBuffers {
    bins: Vec<PartialSequence>,
    ready: VecDeque<Sample>,
    buffered_docs: Vec<Vec<i64>>,
}

pub struct PackDocuments<T> {
    input: T,
    buffers: Mutex<PackBuffers>,
    sequence_length: usize,
    field: String,
    pad_token: i64,
    eos_token: i64,
    buffer_size: usize,
    drop_long: bool,
    add_eos: bool,
}

impl<T> PackDocuments<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input: T,
        sequence_length: usize,
        field: String,
        pad_token: i64,
        eos_token: i64,
        buffer_size: usize,
        drop_long: bool,
        add_eos: bool,
    ) -> Result<Self> {
        if sequence_length == 0 {
            crate::bail!("sequence_length cannot be 0 in PackDocuments");
        }

        if buffer_size == 0 {
            crate::bail!("buffer_size should be strictly positive");
        }

        let buffers = PackBuffers { bins: vec![], ready: VecDeque::new(), buffered_docs: vec![] };

        let s = Self {
            input,
            buffers: Mutex::new(buffers),
            sequence_length,
            field,
            pad_token,
            eos_token,
            buffer_size,
            drop_long,
            add_eos,
        };
        Ok(s)
    }

    fn run_packing(&self, buffers: &mut PackBuffers) -> Result<()> {
        // Run first fit decreasing bin packing
        buffers.buffered_docs.sort_by_key(|doc| Reverse(doc.len()));
        let eos = if self.add_eos { Some(self.eos_token) } else { None };
        let eos_len = if self.add_eos { 1 } else { 0 };

        for doc_tokens in buffers.buffered_docs.drain(..) {
            let doc_len = doc_tokens.len() + eos_len;

            if doc_len > self.sequence_length {
                if self.drop_long {
                    continue;
                } else {
                    let truncated: Vec<i64> =
                        doc_tokens.into_iter().take(self.sequence_length - eos_len).collect();
                    let mut bin = PartialSequence::new();
                    bin.push_document(&truncated, eos);
                    let sample =
                        bin.to_sample(self.sequence_length, self.pad_token, &self.field)?;
                    buffers.ready.push_back(sample);
                    continue;
                }
            }
            let mut placed = false;
            for bin in &mut buffers.bins {
                if bin.remaining_capacity(self.sequence_length) >= doc_len {
                    bin.push_document(&doc_tokens, eos);
                    placed = true;
                    break;
                }
            }

            if !placed {
                let mut new_bin = PartialSequence::new();
                new_bin.push_document(&doc_tokens, eos);
                buffers.bins.push(new_bin);
            }
        }

        for bin in buffers.bins.drain(..) {
            let sample = bin.to_sample(self.sequence_length, self.pad_token, &self.field)?;
            buffers.ready.push_back(sample);
        }

        Ok(())
    }

    fn extract_tokens(&self, sample: &Sample) -> Result<Vec<i64>> {
        let array = match sample.get(&self.field) {
            Some(arr) => arr,
            None => crate::bail!("missing field '{}' in sample", self.field),
        };
        let tokens: Vec<u32> = array.to_vec1()?;
        Ok(tokens.into_iter().map(|x| x as i64).collect())
    }
}

impl<T: Stream> Stream for PackDocuments<T> {
    fn next(&self) -> Result<Option<Sample>> {
        loop {
            {
                let mut buffers = self.buffers.lock()?;
                if let Some(sample) = buffers.ready.pop_front() {
                    return Ok(Some(sample));
                }
            }

            let mut input_exhausted = false;
            loop {
                let sample = match self.input.next()? {
                    None => {
                        input_exhausted = true;
                        break;
                    }
                    Some(sample) => sample,
                };

                let tokens = self.extract_tokens(&sample)?;
                let mut buffers = self.buffers.lock()?;
                buffers.buffered_docs.push(tokens);

                if buffers.buffered_docs.len() >= self.buffer_size {
                    break;
                }
            }

            {
                let mut buffers = self.buffers.lock()?;
                if !buffers.buffered_docs.is_empty() {
                    self.run_packing(&mut buffers)?;
                }
            }

            // If input is exhausted and nothing was produced, we're done
            if input_exhausted {
                let buffers = self.buffers.lock()?;
                if buffers.ready.is_empty() {
                    return Ok(None);
                }
            }
        }
    }
}
