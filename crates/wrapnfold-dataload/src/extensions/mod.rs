use std::marker::PhantomData;
use anyhow::Result;
use burn::data::dataset::{Dataset, DatasetError};

pub trait BetterMapper<I, O>: Send + Sync {
    fn map(&self, item: I) -> Result<O, DatasetError>;
}

pub struct FunctionalMapper<I, O> {
    mapper: Box<dyn Fn(I) -> Result<O, DatasetError> + Send + Sync>,
}

impl<I, O> BetterMapper<I, O> for FunctionalMapper<I, O> {
    fn map(&self, item: I) -> Result<O, DatasetError> {
        (*self.mapper)(item)
    }
}

pub struct BetterMappedDataset<D: Dataset<I>, I: Send + Sync, O: Send + Sync, M: BetterMapper<I, O>> {
    dataset: D,
    mapper: M,
    _phantom_i: PhantomData<I>,
    _phantom_o: PhantomData<O>,
}

impl<D: Dataset<I>, I: Send + Sync, O: Send + Sync, M: BetterMapper<I, O>> BetterMappedDataset<D, I, O, M> {
    pub fn new(dataset: D, mapper: M) -> Self {
        Self {
            dataset,
            mapper,
            _phantom_i: PhantomData,
            _phantom_o: PhantomData,
        }
    }
}

impl<D: Dataset<I>, I: Send + Sync, O: Send + Sync> BetterMappedDataset<D, I, O, FunctionalMapper<I, O>> {
    pub fn functional_new(dataset: D, mapper: impl Fn(I) -> Result<O, DatasetError> + Send + Sync + 'static) -> Self {
        Self::new(dataset, FunctionalMapper { mapper: Box::new(mapper) })
    }
}

impl<D: Dataset<I>, I: Send + Sync, O: Send + Sync, M: BetterMapper<I, O>> Dataset<O> for BetterMappedDataset<D, I, O, M> {
    fn len(&self) -> usize {
        self.dataset.len()
    }

    fn is_empty(&self) -> bool {
        self.dataset.is_empty()
    }
    
    fn get(&self, index: usize) -> Result<O, DatasetError> {
        self.dataset.get(index).map(|item| self.mapper.map(item)).flatten()
    }
}

