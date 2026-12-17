#![cfg(feature = "derive")]

use core::marker::PhantomData;
use cx_erase::Erase;

#[derive(Erase, Eq, PartialEq, Debug)]
struct Fields {
    a: usize,
    b: u8,
    c: u32,
}

#[cfg(feature = "alloc")]
#[derive(Erase)]
struct Nested {
    a: Option<Fields>,
    b: String,
    c: Vec<usize>,
    d: bool,
    e: Box<[u8; 4]>,
}

#[derive(Erase, Debug, PartialEq)]
struct TestTuple(usize, u8);

#[derive(Erase, Debug, PartialEq)]
enum TestEnum {
    A(u32, u8),
    B { x: usize, y: bool },
    C,
}

#[derive(Erase, Debug, PartialEq)]
struct Generic<T, const N: usize>
where
    T: Copy,
{
    a: [T; N],
    b: PhantomData<T>,
}

// A same-named inherent method must not shadow the trait method in derived code.
#[derive(Debug, PartialEq)]
struct Shadowed(u32);
impl Shadowed {
    #[allow(dead_code)]
    fn erase(&mut self) {}
}
impl Erase for Shadowed {
    fn erase(&mut self) {
        self.0.erase();
    }
}
#[derive(Erase)]
struct HoldsShadowed(Shadowed);

mod no_trait_in_scope {
    #[derive(cx_erase::Erase)]
    pub struct Key(pub [u8; 2]);
}

#[test]
fn test_erase_struct() {
    let mut test = Fields { a: 1, b: 2, c: 3 };
    test.erase();
    assert_eq!(test, Fields { a: 0, b: 0, c: 0 });
}

#[test]
fn test_erase_derive_tuple_and_enum() {
    let mut t = TestTuple(7, 9);
    t.erase();
    assert_eq!(t, TestTuple(0, 0));

    let mut e = TestEnum::A(1, 2);
    e.erase();
    assert_eq!(e, TestEnum::A(0, 0));

    let mut e = TestEnum::B { x: 5, y: true };
    e.erase();
    assert_eq!(e, TestEnum::B { x: 0, y: false });

    let mut e = TestEnum::C;
    e.erase();
    assert_eq!(e, TestEnum::C);
}

#[test]
fn test_erase_derive_generic_and_qualified() {
    let mut g = Generic::<u16, 3> {
        a: [1, 2, 3],
        b: PhantomData,
    };
    g.erase();
    assert_eq!(g.a, [0; 3]);

    let mut h = HoldsShadowed(Shadowed(7));
    h.erase();
    assert_eq!(h.0, Shadowed(0));

    let mut k = no_trait_in_scope::Key([5, 6]);
    cx_erase::Erase::erase(&mut k);
    assert_eq!(k.0, [0, 0]);
}

#[cfg(feature = "alloc")]
#[test]
fn test_erase_nested_struct() {
    let mut test = Nested {
        a: Some(Fields { a: 1, b: 2, c: 3 }),
        b: String::from("test"),
        c: vec![1, 2, 3],
        d: true,
        e: Box::new([9; 4]),
    };
    test.erase();
    assert_eq!(test.a, None);
    assert_eq!(test.b, "");
    assert_eq!(test.c.len(), 0);
    assert!(!test.d);
    assert_eq!(*test.e, [0; 4]);
}

#[test]
fn phantom_type_does_not_need_erase() {
    struct Marker;

    #[derive(Erase)]
    struct Key<T>([u8; 2], PhantomData<T>);

    let mut key = Key::<Marker>([3, 5], PhantomData);
    key.erase();
    assert_eq!(key.0, [0; 2]);
}

#[cfg(feature = "alloc")]
#[test]
fn recursive_generic_fields_are_erased() {
    #[derive(Erase)]
    enum List<T> {
        End,
        More(T, Box<List<T>>),
    }

    let mut list = List::More(7u8, Box::new(List::More(9, Box::new(List::End))));
    list.erase();
    let List::More(0, tail) = list else { panic!() };
    assert!(matches!(*tail, List::More(0, _)));

    #[derive(Erase)]
    struct Node<T> {
        value: T,
        next: Option<Box<Self>>,
    }

    let mut node = Node {
        value: 3u32,
        next: Some(Box::new(Node {
            value: 4,
            next: None,
        })),
    };
    node.erase();
    assert_eq!(node.value, 0);
    assert!(node.next.is_none());
}

#[test]
fn variant_field_can_share_a_name_with_a_static() {
    #[allow(non_upper_case_globals)]
    static stdin: u8 = 42;

    #[derive(Erase)]
    enum Stream {
        Open { stdin: u8 },
    }

    let mut stream = Stream::Open { stdin };
    stream.erase();
    assert!(matches!(stream, Stream::Open { stdin: 0 }));
    assert_eq!(stdin, 42);
}

#[test]
fn qualified_field_with_same_name_keeps_its_bound() {
    mod other {
        #[derive(cx_erase::Erase)]
        pub struct Key<T>(pub T);
    }

    #[derive(Erase)]
    struct Key<T>(other::Key<T>);

    let mut key = Key(other::Key(7u8));
    key.erase();
    assert!(matches!(key, Key(other::Key(0))));
}

#[test]
#[cfg(feature = "alloc")]
fn recursion_through_an_alias_or_a_wrapper() {
    type Next<T> = Option<Box<List<T>>>;
    #[derive(Erase)]
    struct List<T>(T, Next<T>);

    #[derive(Erase)]
    struct Branch<A, B>(A, B);
    #[derive(Erase)]
    enum Tree<T> {
        Empty,
        Next(Box<Branch<T, Tree<T>>>),
    }

    let mut list = List(7u8, Some(Box::new(List(8, None))));
    list.erase();
    assert!(matches!(list, List(0, None)));

    let mut tree = Tree::Next(Box::new(Branch(3u8, Tree::Empty)));
    tree.erase();
    assert!(matches!(tree, Tree::Next(branch) if branch.0 == 0));
}

mod nested {
    #[derive(cx_erase::Erase)]
    pub struct Entry<T>(pub T);
}

#[test]
fn absolute_path_with_same_name_is_a_distinct_type() {
    #[derive(Erase)]
    struct Entry<T>(crate::nested::Entry<T>);

    let mut entry = Entry(nested::Entry(7u8));
    entry.erase();
    assert!(matches!(entry, Entry(nested::Entry(0))));
}

#[test]
fn bound_on_an_associated_type_does_not_constrain_its_owner() {
    trait Config {
        type Word;
    }
    struct Owner;
    impl Config for Owner {
        type Word = u32;
    }

    #[derive(Erase)]
    struct Pair<C: Config>(C::Word, <C as Config>::Word);

    let mut pair = Pair::<Owner>(10, 11);
    pair.erase();
    assert_eq!((pair.0, pair.1), (0, 0));
}

#[test]
fn explicit_bounds_keep_the_field_call() {
    #[derive(Copy, Clone)]
    struct Marker;
    struct Handle<T>(u8, PhantomData<T>);
    impl<T> Erase for Handle<T> {
        fn erase(&mut self) {
            self.0.erase();
        }
    }

    #[derive(Erase)]
    #[erase(where Handle<T>: Erase)]
    struct Key<T>(Handle<T>)
    where
        T: Copy;

    let mut key = Key::<Marker>(Handle(7, PhantomData));
    key.erase();
    assert!(matches!(key, Key(Handle(0, _))));
}
